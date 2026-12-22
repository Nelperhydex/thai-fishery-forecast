#!/usr/bin/env python3
"""
Unified Automated Fishery Price Forecasting & Ocean Pulse Radar Pipeline (v4.3 Production)
=========================================================================================
Upgrades in v4.3:
- SARIMAX exogenous fix: retains binary is_closed_season column unclipped alongside
  Z-score clipped [-2.5, 2.5] continuous regressors (log yield & diesel price).
- Future diesel forecasting with damped drift / env override (DIESEL_FORECAST_DRIFT)
  instead of flat constant extrapolation.
- Safe national aggregation (zone_en == "ALL"): requires all 4 sub-zones before computing
  ALL average (or supports seasonal-weighted imputation via PARTIAL_ALL_STRATEGY=seasonal_weighted)
  and tags estimated yields explicitly in data_source.
- Eliminated silent fallbacks: added retries & backup diesel API, explicit is_live flags
  (diesel_is_live, weather_is_live, news_is_live), data freshness tracking (latest_price_date,
  data_lag_months, data_lag_days, is_data_stale), and webhook alerts when data lags > 45 days
  or live feeds fail.
- Hardened statistical & plotting edge cases against NaN pearsonr, short-series ValueError,
  and empty-dataframe IndexError.
"""

import argparse
import io
import json
import math
import os
import re
import time
import urllib.parse
import urllib.request
import warnings
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller

warnings.filterwarnings("ignore")

BKK_TZ = timezone(timedelta(hours=7))
NOW_BKK = datetime.now(BKK_TZ)
TODAY_STR = NOW_BKK.strftime("%Y-%m-%d")
UPDATED_AT_STR = NOW_BKK.strftime("%d %b %Y • %H:%M น.")

HIST_CSV = "fishery_yield_price_data.csv"
MANUAL_UPDATES_CSV = "monthly_manual_updates.csv"
REPORT_CSV = "latest_forecast_report.csv"
TIMESERIES_CSV = "latest_forecast_timeseries.csv"
HISTORY_LOG_CSV = "forecast_history_log.csv"
CHART_PNG = "latest_forecast_chart.png"
NEWS_JSON = "latest_fishery_news.json"

SUB_ZONES = ["UPPER_GULF", "EASTERN_GULF", "CENTRAL_LOWER_GULF", "ANDAMAN"]

ZONE_META = {
    "ALL": {"zone_th": "ภาพรวมทั้งประเทศ", "closed_months": [2, 3, 4, 5]},
    "UPPER_GULF": {"zone_th": "อ่าวไทยตอนบน", "closed_months": [6, 7, 8, 9]},
    "EASTERN_GULF": {"zone_th": "อ่าวไทยฝั่งตะวันออก", "closed_months": [6, 7, 8]},
    "CENTRAL_LOWER_GULF": {"zone_th": "อ่าวไทยตอนกลางและตอนล่าง", "closed_months": [2, 3, 4, 5]},
    "ANDAMAN": {"zone_th": "ทะเลอันดามัน", "closed_months": [4, 5, 6]},
}

SPECIES_META = {
    "กุ้งแชบ๊วย": {"species_en": "Banana Shrimp", "category": "กุ้งทะเล (Marine Shrimp)"},
    "ปูม้า": {"species_en": "Blue Swimming Crab", "category": "ปู (Crabs)"},
    "ปลาทู": {"species_en": "Indo-Pacific Mackerel", "category": "ปลาผิวน้ำ (Pelagic)"},
    "ปลาอินทรี": {"species_en": "Spanish Mackerel", "category": "ปลาผิวน้ำ (Pelagic)"},
    "ปลาหมึกกล้วย": {"species_en": "Squid", "category": "หมึก (Cephalopods)"},
    "ปลาทรายแดง": {"species_en": "Threadfin Bream", "category": "ปลาหน้าดิน (Demersal)"},
}

SEASONAL_CONTEXT_MAP = {
    1: "ฤดูหนาว/ลมมรสุมตะวันออกเฉียงเหนือ",
    2: "เริ่มฤดูปิดอ่าวไทยตอนกลาง (วางไข่เลี้ยงตัว)",
    3: "ช่วงฤดูปิดอ่าวไทยตอนกลาง/ฤดูแล้ง",
    4: "ช่วงฤดูปิดอ่าวไทยและเริ่มปิดฝั่งอันดามัน",
    5: "เปิดอ่าวไทยตอนกลาง/เริ่มมรสุมตะวันตกเฉียงใต้",
    6: "มรสุมตะวันตกเฉียงใต้/ปิดอ่าวฝั่งตะวันออก",
    7: "ช่วงมรสุมตะวันตกเฉียงใต้/สัตว์น้ำชุกชุมบางพื้นที่",
    8: "ช่วงจับสัตว์น้ำชุกชุมสูงสุด",
    9: "ปลายมรสุมตะวันตกเฉียงใต้",
    10: "ช่วงเปลี่ยนผ่านมรสุม",
    11: "เริ่มมรสุมตะวันออกเฉียงเหนือ (อ่าวไทยคลื่นแรง)",
    12: "มรสุมตะวันออกเฉียงเหนือ/เทศกาลส่งท้ายปี",
}

PROVINCE_COORDS = {
    "สมุทรสาคร": {"x": 212, "y": 258, "region": "อ่าวไทยตอนบน", "zone_en": "UPPER_GULF", "lat": 13.54, "lon": 100.27, "port": "สะพานปลามหาชัย"},
    "สมุทรสงคราม": {"x": 198, "y": 270, "region": "อ่าวไทยตอนบน", "zone_en": "UPPER_GULF", "lat": 13.41, "lon": 100.00, "port": "ตลาดปลาแม่กลอง"},
    "เพชรบุรี": {"x": 192, "y": 302, "region": "อ่าวไทยตอนบน", "zone_en": "UPPER_GULF", "lat": 13.11, "lon": 99.94, "port": "ท่าเรือบ้านแหลม-ชะอำ"},
    "ประจวบคีรีขันธ์": {"x": 182, "y": 368, "region": "อ่าวไทยตอนกลางและตอนล่าง", "zone_en": "CENTRAL_LOWER_GULF", "lat": 11.81, "lon": 99.79, "port": "ท่าเรือคลองวาฬ-ปราณบุรี"},
    "ชลบุรี": {"x": 248, "y": 278, "region": "อ่าวไทยฝั่งตะวันออก", "zone_en": "EASTERN_GULF", "lat": 13.36, "lon": 100.98, "port": "สะพานปลาอ่างศิลา-แสมสาร"},
    "ระยอง": {"x": 272, "y": 302, "region": "อ่าวไทยฝั่งตะวันออก", "zone_en": "EASTERN_GULF", "lat": 12.68, "lon": 101.28, "port": "ท่าเรือบ้านเพ-ปากน้ำประแส"},
    "จันทบุรี": {"x": 305, "y": 312, "region": "อ่าวไทยฝั่งตะวันออก", "zone_en": "EASTERN_GULF", "lat": 12.61, "lon": 102.10, "port": "ท่าเรือปากน้ำแหลมสิงห์"},
    "ตราด": {"x": 334, "y": 334, "region": "อ่าวไทยฝั่งตะวันออก", "zone_en": "EASTERN_GULF", "lat": 12.24, "lon": 102.51, "port": "ท่าเรือคลองใหญ่"},
    "ชุมพร": {"x": 172, "y": 442, "region": "อ่าวไทยตอนกลางและตอนล่าง", "zone_en": "CENTRAL_LOWER_GULF", "lat": 10.49, "lon": 99.18, "port": "ท่าเรือปากน้ำชุมพร"},
    "สุราษฎร์ธานี": {"x": 185, "y": 505, "region": "อ่าวไทยตอนกลางและตอนล่าง", "zone_en": "CENTRAL_LOWER_GULF", "lat": 9.14, "lon": 99.33, "port": "ท่าเรือดอนสัก-อ่าวบ้านดอน"},
    "นครศรีธรรมราช": {"x": 214, "y": 545, "region": "อ่าวไทยตอนกลางและตอนล่าง", "zone_en": "CENTRAL_LOWER_GULF", "lat": 8.43, "lon": 99.96, "port": "ท่าเรือปากพนัง-ขนอม"},
    "สงขลา": {"x": 242, "y": 612, "region": "อ่าวไทยตอนกลางและตอนล่าง", "zone_en": "CENTRAL_LOWER_GULF", "lat": 7.19, "lon": 100.59, "port": "ท่าเทียบเรือประมงสงขลา"},
    "ปัตตานี": {"x": 275, "y": 635, "region": "อ่าวไทยตอนกลางและตอนล่าง", "zone_en": "CENTRAL_LOWER_GULF", "lat": 6.86, "lon": 101.25, "port": "สะพานปลาปัตตานี"},
    "ระนอง": {"x": 146, "y": 465, "region": "ทะเลอันดามัน", "zone_en": "ANDAMAN", "lat": 9.96, "lon": 98.63, "port": "ท่าเทียบเรือประมงระนอง"},
    "พังงา": {"x": 135, "y": 525, "region": "ทะเลอันดามัน", "zone_en": "ANDAMAN", "lat": 8.45, "lon": 98.52, "port": "ท่าเรือคุระบุรี-ทับละมุ"},
    "ภูเก็ต": {"x": 132, "y": 558, "region": "ทะเลอันดามัน", "zone_en": "ANDAMAN", "lat": 7.88, "lon": 98.39, "port": "ท่าเทียบเรือประมงภูเก็ต"},
    "กระบี่": {"x": 156, "y": 556, "region": "ทะเลอันดามัน", "zone_en": "ANDAMAN", "lat": 8.08, "lon": 98.90, "port": "ท่าเรือคลองจิหลาด-ลันตา"},
    "ตรัง": {"x": 175, "y": 592, "region": "ทะเลอันดามัน", "zone_en": "ANDAMAN", "lat": 7.56, "lon": 99.61, "port": "ท่าเรือกันตัง"},
    "สตูล": {"x": 198, "y": 630, "region": "ทะเลอันดามัน", "zone_en": "ANDAMAN", "lat": 6.62, "lon": 100.06, "port": "ท่าเรือตำมะลัง-ปากบารา"},
}

CLOSED_SEASON_ZONES = [
    {
        "id": "central_gulf",
        "name": "เขตปิดอ่าวไทยตอนกลาง (ประจวบฯ–ชุมพร–สุราษฎร์ฯ)",
        "zone_en": "CENTRAL_LOWER_GULF",
        "period_th": "15 ก.พ. – 15 พ.ค. (และต่อเนื่อง 16 พ.ค. – 14 มิ.ย.)",
        "months": [2, 3, 4, 5],
        "color": "#f43f5e",
        "coords": [[11.95, 99.78], [11.95, 100.45], [9.05, 100.35], [9.05, 99.22], [10.45, 99.18]]
    },
    {
        "id": "upper_gulf",
        "name": "เขตปิดอ่าวไทยรูปตัว ก (อ่าวไทยตอนบน)",
        "zone_en": "UPPER_GULF",
        "period_th": "15 มิ.ย. – 30 ก.ย. (แบ่งระยะตะวันตก/ตะวันออก)",
        "months": [6, 7, 8, 9],
        "color": "#f59e0b",
        "coords": [[13.52, 99.95], [13.52, 100.95], [12.55, 100.92], [12.55, 99.90]]
    },
    {
        "id": "eastern_gulf",
        "name": "เขตอนุรักษ์อ่าวไทยฝั่งตะวันออก (ระยอง–ตราด)",
        "zone_en": "EASTERN_GULF",
        "period_th": "มิ.ย. – ส.ค. (ฤดูวางไข่สัตว์น้ำชายฝั่งตะวันออก)",
        "months": [6, 7, 8],
        "color": "#a855f7",
        "coords": [[12.68, 101.10], [12.65, 102.55], [11.65, 102.55], [11.95, 101.05]]
    },
    {
        "id": "andaman",
        "name": "เขตปิดอ่าวฝั่งทะเลอันดามัน (ภูเก็ต–พังงา–กระบี่–ตรัง)",
        "zone_en": "ANDAMAN",
        "period_th": "1 เม.ย. – 30 มิ.ย.",
        "months": [4, 5, 6],
        "color": "#06b6d4",
        "coords": [[9.20, 98.15], [9.20, 98.65], [7.20, 99.65], [7.20, 98.20]]
    }
]

SPECIES_LORE_DB = [
    {
        "id": "platu",
        "species_th": "ปลาทู",
        "name_th": "ปลาทูแม่กลอง (Indo-Pacific Mackerel)",
        "name_en": "Indo-Pacific Mackerel",
        "sci_name": "Rastrelliger brachysoma",
        "emoji": "🐟",
        "rarity": "SSR",
        "keywords": ["ปลาทู", "แม่กลอง", "อ่าวไทย"],
        "habitat": "อ่าวไทยตอนบน (สมุทรสงคราม - เพชรบุรี) และอ่าวไทยตอนกลาง",
        "stats": {"news_hype": 92, "taste_score": 98, "market_value": 85},
        "secret_fact": "ปลาทูที่อ้วนมันที่สุดคือช่วงปลายปีหลังมรสุม เพราะแพลงก์ตอนในอ่าวไทยตอนบนอุดมสมบูรณ์จนทำให้ลำตัวสั้นป้อม คอหักเป็นเอกลักษณ์",
        "signature_dish": "ปลาทูต้มมะดันพริกขี้หนูสวน & น้ำพริกกะปิปลาทูทอด",
        "conservation_note": "งดจับช่วงฤดูปิดอ่าววางไข่ (ก.พ. - พ.ค.) เพื่อให้ลูกปลาทูโตทันขนาดตลาด 14-16 ซม."
    },
    {
        "id": "banana_shrimp",
        "species_th": "กุ้งแชบ๊วย",
        "name_th": "กุ้งแชบ๊วยทะเล (Banana Shrimp)",
        "name_en": "Banana Shrimp",
        "sci_name": "Fenneropenaeus merguiensis",
        "emoji": "🦐",
        "rarity": "SSR",
        "keywords": ["กุ้ง", "กุ้งแชบ๊วย", "ส่งออก", "ฟาร์ม"],
        "habitat": "ชายฝั่งอ่าวไทยและทะเลอันดามัน",
        "stats": {"news_hype": 95, "taste_score": 94, "market_value": 97},
        "secret_fact": "กุ้งแชบ๊วยธรรมชาติอาศัยอยู่ตามพื้นโคลนปนทรายใกล้ปากแม่น้ำ เปลือกบางใส เนื้อหวานกรอบตามธรรมชาติและมีมูลค่าทางเศรษฐกิจสูงอันดับต้นๆ",
        "signature_dish": "กุ้งแชบ๊วยอบเกลือ & กุ้งแชบ๊วยผัดพริกเกลือ",
        "conservation_note": "เลือกใช้อวนตาห่างตามมาตรฐานประมงยั่งยืนเพื่อรักษาพันธุ์กุ้งวัยอ่อน"
    },
    {
        "id": "blue_crab",
        "species_th": "ปูม้า",
        "name_th": "ปูม้าอ่าวบ้านดอน (Blue Swimming Crab)",
        "name_en": "Blue Swimming Crab",
        "sci_name": "Portunus pelagicus",
        "emoji": "🦀",
        "rarity": "SR",
        "keywords": ["ปูม้า", "ปู", "ธนาคารปู", "สุราษฎร์"],
        "habitat": "อ่าวบ้านดอน จ.สุราษฎร์ธานี และชายฝั่งทะเลตื้น",
        "stats": {"news_hype": 86, "taste_score": 96, "market_value": 92},
        "secret_fact": "ปูม้าตัวผู้จะมีกระดองสีฟ้าสดลายจุดขาวและก้ามยาวเรียว ส่วนตัวเมียกระดองสีน้ำตาลอมเขียวและมีจับปิ้งกว้างสำหรับอุ้มไข่นับล้านฟอง",
        "signature_dish": "ปูม้านึ่งนมสด & ยำปูม้าไข่ดองน้ำปลา",
        "conservation_note": "พบปูม้ามีไข่นอกกระดอง ส่งคืนธนาคารปูม้าชุมชนเพื่อเพาะฟักคืนทะเล"
    },
    {
        "id": "squid",
        "species_th": "ปลาหมึกกล้วย",
        "name_th": "ปลาหมึกกล้วย (Squid)",
        "name_en": "Squid",
        "sci_name": "Uroteuthis chinensis",
        "emoji": "🦑",
        "rarity": "SR",
        "keywords": ["หมึก", "ปลาหมึก", "หมึกกล้วย", "ไดหมึก"],
        "habitat": "น่านน้ำอ่าวไทยและทะเลอันดามัน",
        "stats": {"news_hype": 88, "taste_score": 95, "market_value": 90},
        "secret_fact": "ปลาหมึกกล้วยมีเซลล์เม็ดสี (Chromatophores) นับล้านจุดที่เปลี่ยนสีและลวดลายได้ในเสี้ยววินาทีเพื่อสื่อสารและพรางตัวในน้ำลึก",
        "signature_dish": "ปลาหมึกกล้วยย่างเตาถ่านน้ำจิ้มซีฟู้ด & หมึกไข่นึ่งมะนาว",
        "conservation_note": "หลีกเลี่ยงการจับหมึกขนาดเล็กและร่วมวางซั้งเชือกเป็นแหล่งวางไข่"
    },
    {
        "id": "spanish_mackerel",
        "species_th": "ปลาอินทรี",
        "name_th": "ปลาอินทรีบั้ง (Spanish Mackerel)",
        "name_en": "Spanish Mackerel",
        "sci_name": "Scomberomorus commerson",
        "emoji": "🐠",
        "rarity": "SSR",
        "keywords": ["ปลาอินทรี", "อินทรี", "ปลาผิวน้ำ"],
        "habitat": "อ่าวไทยฝั่งตะวันออกและทะเลอันดามัน",
        "stats": {"news_hype": 84, "taste_score": 93, "market_value": 91},
        "secret_fact": "ปลาอินทรีเป็นนักล่าความเร็วสูงในมวลน้ำเปิด สามารถพุ่งตัวจับเหยื่อได้เร็วกว่า 50 กม./ชม. เนื้อแน่นสีขาวนวลนิยมทำปลาอินทรีแดดเดียวและสเต็กปลา",
        "signature_dish": "ปลาอินทรีทอดราดน้ำปลา & แกงส้มปลาอินทรียอดมะพร้าว",
        "conservation_note": "ทำการประมงด้วยเบ็ดราวและอวนลอยตาห่างลดการติดสัตว์น้ำพลอยได้"
    },
    {
        "id": "threadfin_bream",
        "species_th": "ปลาทรายแดง",
        "name_th": "ปลาทรายแดง (Threadfin Bream)",
        "name_en": "Threadfin Bream",
        "sci_name": "Nemipterus hexodon",
        "emoji": "🐡",
        "rarity": "R",
        "keywords": ["ปลาทรายแดง", "ปลาหน้าดิน", "ซูริมิ"],
        "habitat": "พื้นทะเลโคลนปนทรายความลึก 20-60 เมตร",
        "stats": {"news_hype": 78, "taste_score": 87, "market_value": 82},
        "secret_fact": "ปลาทรายแดงเป็นวัตถุดิบหลักสำคัญของอุตสาหกรรมแปรรูปซูริมิ (Surimi) และลูกชิ้นปลาคุณภาพสูงของไทยเพราะเนื้อขาวละเอียดมีความยืดหยุ่นดีเยี่ยม",
        "signature_dish": "ปลาทรายแดงทอดขมิ้นกรอบ & ข้าวต้มปลาทรายแดง",
        "conservation_note": "ควบคุมขนาดตาอวนก้นถุงตามประกาศกรมประมงเพื่อรักษาระบบนิเวศหน้าดิน"
    }
]

DEFAULT_CURIOSITIES = [
    {
        "id": "cur-1",
        "badge": "ล้ำยุค",
        "title": "โดรนใต้น้ำ AI สแกนสุขภาพปลาในกระชังเรียลไทม์",
        "summary": "ฟาร์มประมงยุคใหม่เริ่มใช้กล้องใต้น้ำผสาน AI นับจำนวนปรสิต ประเมินน้ำหนักเฉลี่ย และวัดออกซิเจนละลายน้ำอัตโนมัติ ช่วยลดการสูญเสียได้กว่า 25%",
        "source": "Marine Tech Digest",
        "accent": "from-cyan-500 to-blue-600",
        "icon": "🤖"
    },
    {
        "id": "cur-2",
        "badge": "แปลกแต่จริง",
        "title": "ปลาไหลมอเรย์มีขากรรไกรชุดที่ 2 ซ่อนอยู่ในลำคอ!",
        "summary": "เหมือนหลุดมาจากหนังไซไฟ ปลาไหลมอเรย์มีขากรรไกรชั้นใน (Pharyngeal Jaws) ที่พุ่งออกมางับเหยื่อแล้วลากลงคอได้ทันที",
        "source": "Deep Ocean Wonders",
        "accent": "from-purple-500 to-indigo-600",
        "icon": "🐉"
    },
    {
        "id": "cur-3",
        "badge": "ไวรัลชาวเล",
        "title": "ซั้งเชือกภูมิปัญญาพื้นบ้าน เปลี่ยนทะเลทรายใต้น้ำเป็นคอนโดปลา",
        "summary": "ชาวประมงพื้นบ้านร่วมกันปักซั้งทางมะพร้าวและเชือกฟาง เพียง 3 สัปดาห์ก็มีสาหร่ายเกาะและฝูงลูกปลาเล็กปลาน้อยเข้ามาอาศัยนับหมื่นตัว",
        "source": "เรื่องเล่าชาวเล",
        "accent": "from-emerald-500 to-teal-600",
        "icon": "🏝️"
    },
    {
        "id": "cur-4",
        "badge": "สถิติทะเล",
        "title": "หญ้าทะเล 1 ไร่ กักเก็บคาร์บอนได้เร็วกว่าป่าบกถึง 35 เท่า",
        "summary": "แหล่งหญ้าทะเลในฝั่งอันดามันและอ่าวไทยไม่ได้เป็นแค่บ้านของพะยูนและปูม้า แต่ยังเป็นเครื่องดูดซับ Blue Carbon ระดับโลก",
        "source": "Blue Carbon Watch",
        "accent": "from-amber-500 to-orange-600",
        "icon": "🌿"
    }
]


def _parse_diesel_payload(data):
    """Extract Thai diesel price from chnwt or Bangchak-style JSON payloads."""
    if isinstance(data, dict):
        stations = data.get("response", {}).get("stations", {})
        if isinstance(stations, dict) and stations:
            for st_key in ["ptt", "bcp", "shell", "pt", "caltex"]:
                st = stations.get(st_key, {})
                for fuel_key in ["diesel_b7", "diesel", "hi_diesel_s", "diesel_b20"]:
                    val = st.get(fuel_key, {}).get("price")
                    if val:
                        try:
                            p = float(str(val).replace(",", "").strip())
                            if 15.0 <= p <= 80.0:
                                return round(p, 2), f"Live Oil API ({st_key.upper()})"
                        except Exception:
                            pass
        oil_list = data.get("OilList")
        if isinstance(oil_list, str):
            try:
                oil_list = json.loads(oil_list)
            except Exception:
                oil_list = []
        if isinstance(oil_list, list):
            for item in oil_list:
                name = str(item.get("OilName", "")).lower()
                if "ดีเซล" in name or "diesel" in name:
                    val = item.get("PriceToday") or item.get("price")
                    if val:
                        try:
                            p = float(str(val).replace(",", "").strip())
                            if 15.0 <= p <= 80.0:
                                return round(p, 2), "Live Oil API (BCP Backup)"
                        except Exception:
                            pass
    elif isinstance(data, list):
        for item in data:
            if isinstance(item, dict):
                res = _parse_diesel_payload(item)
                if res:
                    return res
    return None


def fetch_live_thai_diesel_price(fallback_price=32.94, retries=3):
    env_override = os.environ.get("OVERRIDE_DIESEL_THB", "").strip()
    if env_override:
        try:
            return round(float(env_override), 2), "Env Override Diesel", True
        except Exception as e:
            print(f"[WARN] Invalid OVERRIDE_DIESEL_THB='{env_override}': {e}")

    api_urls = [
        "https://api.chnwt.dev/thai-oil-api/latest",
        "https://oil-price.bangchak.co.th/ApiOilPrice2/th",
    ]
    extra_backup = os.environ.get("BACKUP_DIESEL_API_URL", "").strip()
    if extra_backup:
        api_urls.append(extra_backup)

    for url in api_urls:
        for attempt in range(1, retries + 1):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "FisheryForecastV43/1.0"})
                with urllib.request.urlopen(req, timeout=8) as resp:
                    raw = resp.read().decode("utf-8", errors="ignore")
                    data = json.loads(raw)
                    parsed = _parse_diesel_payload(data)
                    if parsed:
                        return parsed[0], parsed[1], True
            except Exception as e:
                print(f"[WARN] Diesel API attempt {attempt}/{retries} failed ({url}): {e}")
                if attempt < retries:
                    time.sleep(1.0)
    print(f"[WARN] All live diesel APIs failed; falling back to historical price {fallback_price:.2f} THB/L.")
    return round(float(fallback_price), 2), "Last Historical Diesel (Fallback)", False


def normalize_google_sheet_url(url):
    url = url.strip()
    if not url:
        return ""
    if "export?format=csv" in url or "output=csv" in url or url.endswith(".csv"):
        return url
    if "/spreadsheets/d/e/" in url:
        fixed = url.replace("/pubhtml", "/pub")
        sep = "&" if "?" in fixed else "?"
        return f"{fixed}{sep}output=csv"
    match = re.search(r"/spreadsheets/d/([a-zA-Z0-9-_]+)", url)
    if match:
        sheet_id = match.group(1)
        gid_match = re.search(r"gid=(\d+)", url)
        gid = gid_match.group(1) if gid_match else "0"
        return f"https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=csv&gid={gid}"
    return url


def ingest_external_monthly_data(df_hist, live_diesel_price):
    incoming_frames = []
    sheet_url = os.environ.get("GOOGLE_SHEETS_CSV_URL", "").strip()
    required_cols = {"date", "zone_en", "species_th", "price_thb_kg"}

    def _prep_incoming_df(df_in, default_source):
        df_in = df_in.copy()
        df_in.columns = [str(c).replace("\ufeff", "").strip() for c in df_in.columns]
        if not required_cols.issubset(set(df_in.columns)):
            return pd.DataFrame()
        df_in = df_in.dropna(subset=["date", "zone_en", "species_th", "price_thb_kg"]).copy()
        if df_in.empty:
            return df_in
        if "data_source" not in df_in.columns:
            df_in["data_source"] = default_source
        else:
            df_in["data_source"] = df_in["data_source"].apply(
                lambda x: default_source if (pd.isna(x) or not str(x).strip() or str(x).strip().lower() == "nan") else str(x).strip()
            )
        return df_in

    if sheet_url:
        csv_url = normalize_google_sheet_url(sheet_url)
        try:
            req = urllib.request.Request(csv_url, headers={"User-Agent": "FisheryForecastV43/1.0"})
            with urllib.request.urlopen(req, timeout=12) as resp:
                raw_csv = resp.read().decode("utf-8-sig")
                df_sheet = _prep_incoming_df(pd.read_csv(io.StringIO(raw_csv), skipinitialspace=True), "Google Sheets Live Feed")
                if not df_sheet.empty:
                    incoming_frames.append(df_sheet)
                    print(f"[INGEST] Loaded {len(df_sheet)} non-empty rows from GOOGLE_SHEETS_CSV_URL.")
        except Exception as e:
            print(f"[WARN] Could not fetch GOOGLE_SHEETS_CSV_URL: {e}")

    if os.path.exists(MANUAL_UPDATES_CSV) and os.path.getsize(MANUAL_UPDATES_CSV) > 0:
        try:
            df_man = _prep_incoming_df(pd.read_csv(MANUAL_UPDATES_CSV, comment="#", skipinitialspace=True), "Monthly Manual Update CSV")
            if not df_man.empty:
                incoming_frames.append(df_man)
                print(f"[INGEST] Loaded {len(df_man)} rows from {MANUAL_UPDATES_CSV}.")
        except Exception as e:
            print(f"[WARN] Could not parse {MANUAL_UPDATES_CSV}: {e}")

    if not incoming_frames:
        return df_hist, 0

    df_new = pd.concat(incoming_frames, ignore_index=True)
    if not required_cols.issubset(set(df_new.columns)):
        return df_hist, 0

    cleaned_rows = []
    def _parse_num(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return np.nan
        s = re.sub(r"[^0-9.-]", "", str(v).strip())
        if not s or s in ("-", "."):
            return np.nan
        try:
            return float(s)
        except Exception:
            return np.nan

    def _parse_month_date(v):
        s = str(v).strip()
        if not s or s.lower() in ("nan", "nat", "none"):
            return None
        m_be = re.match(r"^(25[5-9][0-9])[-/](0?[1-9]|1[0-2])(?:[-/](0?[1-9]|[12][0-9]|3[01]))?$", s)
        if m_be:
            ce_y = int(m_be.group(1)) - 543
            return pd.Timestamp(year=ce_y, month=int(m_be.group(2)), day=1)
        dt = pd.to_datetime(s, errors="coerce")
        if pd.isna(dt):
            return None
        return dt.replace(day=1)

    df_new.columns = [str(c).replace("\ufeff", "").strip() for c in df_new.columns]
    for _, row in df_new.iterrows():
        dt = _parse_month_date(row.get("date", ""))
        if dt is None:
            continue
        zone_en = str(row.get("zone_en", "")).strip().upper()
        sp_th = str(row.get("species_th", "")).strip()
        if zone_en not in ZONE_META or sp_th not in SPECIES_META:
            continue
        price = _parse_num(row.get("price_thb_kg", np.nan))
        if np.isnan(price) or price <= 0:
            continue

        yield_estimated = False
        yld_parsed = _parse_num(row.get("yield_tons", np.nan))
        if np.isfinite(yld_parsed) and yld_parsed > 0:
            yld = float(yld_parsed)
        else:
            same_m = df_hist[(df_hist["zone_en"] == zone_en) & (df_hist["species_th"] == sp_th) & (df_hist["month"] == dt.month)]
            yld = float(same_m["yield_tons"].mean()) if not same_m.empty else 500.0
            yield_estimated = True

        diesel_parsed = _parse_num(row.get("diesel_price_thb", np.nan))
        diesel = float(diesel_parsed) if np.isfinite(diesel_parsed) and diesel_parsed > 0 else live_diesel_price
        is_closed = 1 if dt.month in ZONE_META[zone_en]["closed_months"] else 0
        _src_val = row.get("data_source", None)
        raw_src = "Live Monthly Update" if (pd.isna(_src_val) or not str(_src_val).strip() or str(_src_val).strip().lower() == "nan") else str(_src_val).strip()
        if yield_estimated and "(Estimated Yield)" not in raw_src:
            raw_src = f"{raw_src} (Estimated Yield)"
        cleaned_rows.append({
            "date": dt.strftime("%Y-%m-%d"),
            "year": dt.year,
            "month": dt.month,
            "zone_en": zone_en,
            "zone_th": ZONE_META[zone_en]["zone_th"],
            "species_th": sp_th,
            "species_en": SPECIES_META[sp_th]["species_en"],
            "category": SPECIES_META[sp_th]["category"],
            "yield_tons": round(yld, 2),
            "price_thb_kg": round(price, 2),
            "total_value_mthb": round((yld * price) / 1000.0, 2),
            "seasonal_context": SEASONAL_CONTEXT_MAP.get(dt.month, "ปกติ"),
            "diesel_price_thb": round(diesel, 2),
            "is_closed_season": is_closed,
            "data_source": raw_src,
        })

    if not cleaned_rows:
        return df_hist, 0

    df_clean = pd.DataFrame(cleaned_rows)
    partial_strategy = os.environ.get("PARTIAL_ALL_STRATEGY", "strict").strip().lower()
    agg_rows = []
    for (dt_str, sp_th), grp in df_clean[df_clean["zone_en"] != "ALL"].groupby(["date", "species_th"]):
        exists_all = not df_clean[(df_clean["date"] == dt_str) & (df_clean["species_th"] == sp_th) & (df_clean["zone_en"] == "ALL")].empty
        if exists_all:
            continue
        present_zones = set(grp["zone_en"].unique())
        missing_zones = [z for z in SUB_ZONES if z not in present_zones]
        dt = pd.to_datetime(dt_str)

        if not missing_zones:
            tot_y = float(grp["yield_tons"].sum())
            w_price = float(np.average(grp["price_thb_kg"], weights=grp["yield_tons"])) if tot_y > 0 else float(grp["price_thb_kg"].mean())
            avg_d = float(grp["diesel_price_thb"].mean())
            agg_rows.append({
                "date": dt_str,
                "year": dt.year,
                "month": dt.month,
                "zone_en": "ALL",
                "zone_th": ZONE_META["ALL"]["zone_th"],
                "species_th": sp_th,
                "species_en": SPECIES_META[sp_th]["species_en"],
                "category": SPECIES_META[sp_th]["category"],
                "yield_tons": round(tot_y, 2),
                "price_thb_kg": round(w_price, 2),
                "total_value_mthb": round((tot_y * w_price) / 1000.0, 2),
                "seasonal_context": SEASONAL_CONTEXT_MAP.get(dt.month, "ปกติ"),
                "diesel_price_thb": round(avg_d, 2),
                "is_closed_season": 1 if dt.month in ZONE_META["ALL"]["closed_months"] else 0,
                "data_source": "Auto-Aggregated Live Update (4/4 Zones)",
            })
        elif partial_strategy == "seasonal_weighted":
            obs_ratios = []
            for _, zrow in grp.iterrows():
                h_z = df_hist[(df_hist["zone_en"] == zrow["zone_en"]) & (df_hist["species_th"] == sp_th) & (df_hist["month"] == dt.month)]
                if not h_z.empty and float(h_z["price_thb_kg"].mean()) > 0:
                    obs_ratios.append(float(zrow["price_thb_kg"]) / float(h_z["price_thb_kg"].mean()))
            price_ratio = float(np.mean(obs_ratios)) if obs_ratios else 1.0

            blend_yields = list(grp["yield_tons"].astype(float))
            blend_prices = list(grp["price_thb_kg"].astype(float))
            for mz in missing_zones:
                h_m = df_hist[(df_hist["zone_en"] == mz) & (df_hist["species_th"] == sp_th) & (df_hist["month"] == dt.month)]
                if not h_m.empty:
                    blend_yields.append(float(h_m["yield_tons"].mean()))
                    blend_prices.append(float(h_m["price_thb_kg"].mean()) * price_ratio)
            tot_y = float(np.sum(blend_yields))
            w_price = float(np.average(blend_prices, weights=blend_yields)) if tot_y > 0 else float(np.mean(blend_prices))
            avg_d = float(grp["diesel_price_thb"].mean())
            print(f"[WARN] Partial sub-zones for {dt_str} {sp_th} ({len(present_zones)}/4); used seasonal-weighted ALL estimation.")
            agg_rows.append({
                "date": dt_str,
                "year": dt.year,
                "month": dt.month,
                "zone_en": "ALL",
                "zone_th": ZONE_META["ALL"]["zone_th"],
                "species_th": sp_th,
                "species_en": SPECIES_META[sp_th]["species_en"],
                "category": SPECIES_META[sp_th]["category"],
                "yield_tons": round(tot_y, 2),
                "price_thb_kg": round(w_price, 2),
                "total_value_mthb": round((tot_y * w_price) / 1000.0, 2),
                "seasonal_context": SEASONAL_CONTEXT_MAP.get(dt.month, "ปกติ"),
                "diesel_price_thb": round(avg_d, 2),
                "is_closed_season": 1 if dt.month in ZONE_META["ALL"]["closed_months"] else 0,
                "data_source": f"Auto-Aggregated Partial ({len(present_zones)}/4 Zones, Seasonal Weighted)",
            })
        else:
            print(f"[WARN] Skipping ALL aggregation for {dt_str} {sp_th}: incomplete sub-zones ({len(present_zones)}/4; missing {', '.join(missing_zones)}).")

    if agg_rows:
        df_clean = pd.concat([df_clean, pd.DataFrame(agg_rows)], ignore_index=True)

    before_len = len(df_hist)
    df_merged = pd.concat([df_hist, df_clean], ignore_index=True)
    df_merged = df_merged.drop_duplicates(subset=["date", "zone_en", "species_th"], keep="last")
    df_merged["date_dt"] = pd.to_datetime(df_merged["date"])
    df_merged = df_merged.sort_values(["zone_en", "species_th", "date_dt"]).drop(columns=["date_dt"]).reset_index(drop=True)
    added_count = max(0, len(df_merged) - before_len)
    df_merged.to_csv(HIST_CSV, index=False, encoding="utf-8-sig")
    return df_merged, added_count


def calc_mape(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = y_true != 0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)


def safe_pearsonr(x, y):
    """Return (r, p) safely without NaN/ValueError on constant or short arrays."""
    try:
        x_arr = np.asarray(x, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        mask = np.isfinite(x_arr) & np.isfinite(y_arr)
        x_arr, y_arr = x_arr[mask], y_arr[mask]
        if len(x_arr) < 3 or np.std(x_arr) < 1e-12 or np.std(y_arr) < 1e-12:
            return 0.0, 1.0
        r_val, p_val = stats.pearsonr(x_arr, y_arr)
        if not (np.isfinite(r_val) and np.isfinite(p_val)):
            return 0.0, 1.0
        return float(r_val), float(p_val)
    except Exception:
        return 0.0, 1.0


def build_future_exog(g_train, zone_en, steps, live_diesel=None):
    last_dt = g_train["date_dt"].iloc[-1]
    diesel_hist = g_train["diesel_price_thb"].values.astype(float)
    base_diesel = float(live_diesel) if live_diesel is not None else float(diesel_hist[-1])
    closed_m = ZONE_META.get(zone_en, {}).get("closed_months", [2, 3, 4, 5])

    env_drift = os.environ.get("DIESEL_FORECAST_DRIFT", "").strip()
    if env_drift:
        try:
            monthly_drift = float(np.clip(float(env_drift), -1.5, 1.5))
            damping = 1.0
        except Exception:
            monthly_drift, damping = 0.0, 0.5
    else:
        win = min(6, len(diesel_hist))
        if win >= 2:
            raw_slope = (diesel_hist[-1] - diesel_hist[-win]) / float(win - 1)
            monthly_drift = float(np.clip(raw_slope, -0.35, 0.35))
        else:
            monthly_drift = 0.0
        damping = 0.5

    rows = []
    for s in range(1, steps + 1):
        fut_dt = last_dt + pd.DateOffset(months=s)
        m = fut_dt.month
        same_m = g_train[g_train["month"] == m]["yield_tons"]
        exp_yield = float(same_m.mean()) if not same_m.empty else float(g_train["yield_tons"].mean())
        proj_diesel = round(max(20.0, base_diesel + (monthly_drift * damping * s)), 2)
        rows.append([np.log1p(max(exp_yield, 1.0)), proj_diesel, 1.0 if m in closed_m else 0.0])
    return np.array(rows, dtype=float)


def extract_exog_matrix(g):
    return np.column_stack([
        np.log1p(np.maximum(g["yield_tons"].values.astype(float), 1.0)),
        g["diesel_price_thb"].values.astype(float),
        g["is_closed_season"].values.astype(float),
    ])


def _is_forecast_stable(mean, ci_low, ci_high, series):
    if not (np.all(np.isfinite(mean)) and np.all(np.isfinite(ci_low)) and np.all(np.isfinite(ci_high))):
        return False
    s_min = float(np.min(series))
    s_max = float(np.max(series))
    last_v = float(series[-1])
    if np.min(mean) <= max(1.0, s_min * 0.55) or np.max(mean) > s_max * 1.35:
        return False
    if abs(float(mean[0]) - last_v) / max(last_v, 1.0) > 0.22:
        return False
    return True


def _sanitize_ci(mean, ci_low, ci_high, series):
    last_v = float(series[-1])
    diff_std = float(np.std(np.diff(series))) if len(series) > 2 else last_v * 0.04
    max_half = np.maximum(mean * 0.35, 3.0 * diff_std * np.sqrt(np.arange(1, len(mean) + 1)))
    lo = np.maximum(np.maximum(ci_low, mean - max_half), np.maximum(1.0, mean * 0.55))
    hi = np.minimum(ci_high, mean + max_half)
    hi = np.maximum(hi, mean + 0.5)
    lo = np.minimum(lo, mean - 0.5)
    return mean, np.maximum(lo, 1.0), hi


def regularize_monthly_group(g, zone_en):
    """Reindex irregular monthly series onto a continuous MS calendar grid for seasonal models."""
    g_obs = g.sort_values("date_dt").drop_duplicates(subset=["date_dt"], keep="last").reset_index(drop=True)
    full_idx = pd.date_range(start=g_obs["date_dt"].min(), end=g_obs["date_dt"].max(), freq="MS")
    if len(full_idx) == len(g_obs) and (g_obs["date_dt"].values == full_idx.values).all():
        g_reg = g_obs.copy()
        g_reg["_is_observed"] = True
        return g_reg
    obs_dates = set(g_obs["date_dt"].tolist())
    g_reg = g_obs.set_index("date_dt").reindex(full_idx)
    g_reg.index.name = "date_dt"
    for col in ["price_thb_kg", "yield_tons", "diesel_price_thb"]:
        g_reg[col] = pd.to_numeric(g_reg[col], errors="coerce").interpolate(method="linear").ffill().bfill()
    g_reg = g_reg.reset_index()
    g_reg["date"] = g_reg["date_dt"].dt.strftime("%Y-%m-%d")
    g_reg["year"] = g_reg["date_dt"].dt.year
    g_reg["month"] = g_reg["date_dt"].dt.month
    closed_m = ZONE_META.get(zone_en, {}).get("closed_months", [2, 3, 4, 5])
    g_reg["is_closed_season"] = g_reg["month"].apply(lambda m: 1 if int(m) in closed_m else 0)
    g_reg["data_source"] = g_reg["data_source"].ffill().bfill()
    g_reg["_is_observed"] = g_reg["date_dt"].isin(obs_dates)
    return g_reg


def fit_predict_sarimax(series, exog_train, exog_future, steps=6):
    try:
        ex_tr_num = exog_train[:, :2]
        ex_fu_num = exog_future[:, :2]
        mu = ex_tr_num.mean(axis=0)
        sd = ex_tr_num.std(axis=0)
        sd[sd < 1e-6] = 1.0
        ex_tr_scaled = np.clip((ex_tr_num - mu) / sd, -2.5, 2.5)
        ex_fu_scaled = np.clip((ex_fu_num - mu) / sd, -2.5, 2.5)
        if exog_train.shape[1] >= 3 and np.ptp(exog_train[:, 2]) > 0:
            ex_tr = np.hstack([ex_tr_scaled, exog_train[:, 2:3]])
            ex_fu = np.hstack([ex_fu_scaled, exog_future[:, 2:3]])
        else:
            ex_tr = ex_tr_scaled
            ex_fu = ex_fu_scaled
        model = SARIMAX(
            series, exog=ex_tr, order=(1, 1, 1), seasonal_order=(1, 1, 0, 12),
            enforce_stationarity=False, enforce_invertibility=False,
        )
        res = model.fit(disp=False, maxiter=120)
        fc = res.get_forecast(steps=steps, exog=ex_fu)
        mean = np.asarray(fc.predicted_mean, dtype=float)
        ci = np.asarray(fc.conf_int(alpha=0.05), dtype=float)
        if not _is_forecast_stable(mean, ci[:, 0], ci[:, 1], series):
            raise ValueError("SARIMAX (exog) unstable")
        return _sanitize_ci(mean, ci[:, 0], ci[:, 1], series)
    except Exception:
        try:
            model = SARIMAX(
                series, order=(1, 1, 1), seasonal_order=(1, 1, 0, 12),
                enforce_stationarity=False, enforce_invertibility=False,
            )
            res = model.fit(disp=False, maxiter=100)
            fc = res.get_forecast(steps=steps)
            mean = np.asarray(fc.predicted_mean, dtype=float)
            ci = np.asarray(fc.conf_int(alpha=0.05), dtype=float)
            if not _is_forecast_stable(mean, ci[:, 0], ci[:, 1], series):
                raise ValueError("SARIMAX (univariate) unstable")
            return _sanitize_ci(mean, ci[:, 0], ci[:, 1], series)
        except Exception:
            last_val = float(series[-1])
            mean = np.repeat(last_val, steps)
            std = float(np.std(np.diff(series))) if len(series) > 2 else last_val * 0.03
            margin = 1.96 * max(std, last_val * 0.015) * np.sqrt(np.arange(1, steps + 1))
            return _sanitize_ci(mean, mean - margin, mean + margin, series)


def fit_predict_hw(series, steps=6):
    try:
        model = ExponentialSmoothing(
            series, trend="add", damped_trend=True, seasonal="add",
            seasonal_periods=12, initialization_method="estimated",
        )
        res = model.fit(optimized=True)
        mean = np.asarray(res.forecast(steps), dtype=float)
        resid_std = float(np.std(res.resid)) if len(res.resid) > 2 else float(np.std(series)) * 0.03
        margin = 1.96 * max(resid_std, float(np.mean(series)) * 0.015) * np.sqrt(1 + 0.15 * np.arange(1, steps + 1))
        lo, hi = mean - margin, mean + margin
        if not _is_forecast_stable(mean, lo, hi, series):
            raise ValueError("Holt-Winters unstable")
        return _sanitize_ci(mean, lo, hi, series)
    except Exception:
        last_val = float(series[-1])
        mean = np.repeat(last_val, steps)
        margin = np.repeat(last_val * 0.05, steps)
        return _sanitize_ci(mean, mean - margin, mean + margin, series)


def fit_predict_rf_exog(series, months, exog_train, exog_future, steps=6):
    try:
        arr = np.asarray(series, dtype=float)
        m_arr = np.asarray(months, dtype=int)
        if len(arr) <= 13:
            return fit_predict_hw(series, steps=steps)
        X, y = [], []
        for i in range(12, len(arr)):
            sin_m = np.sin(2 * np.pi * m_arr[i] / 12.0)
            cos_m = np.cos(2 * np.pi * m_arr[i] / 12.0)
            ex = exog_train[i]
            X.append([arr[i - 1], arr[i - 2], arr[i - 3], arr[i - 12], sin_m, cos_m, i, ex[0], ex[1], ex[2]])
            y.append(arr[i])
        X = np.array(X)
        y = np.array(y)
        rf = RandomForestRegressor(n_estimators=180, random_state=42, max_depth=7, min_samples_leaf=2)
        rf.fit(X, y)

        hist = list(arr)
        last_m = int(m_arr[-1])
        preds = []
        for s in range(1, steps + 1):
            cur_m = ((last_m - 1 + s) % 12) + 1
            sin_m = np.sin(2 * np.pi * cur_m / 12.0)
            cos_m = np.cos(2 * np.pi * cur_m / 12.0)
            ex = exog_future[s - 1]
            feat = np.array([[hist[-1], hist[-2], hist[-3], hist[-12], sin_m, cos_m, len(arr) - 1 + s, ex[0], ex[1], ex[2]]])
            p = float(rf.predict(feat)[0])
            preds.append(p)
            hist.append(p)

        mean = np.array(preds, dtype=float)
        in_pred = rf.predict(X)
        resid_std = float(np.std(y - in_pred)) if len(y) > 2 else float(np.std(arr)) * 0.03
        margin = 1.96 * max(resid_std, float(np.mean(arr)) * 0.018) * np.sqrt(1 + 0.14 * np.arange(1, steps + 1))
        return mean, np.maximum(mean - margin, 1.0), mean + margin
    except Exception:
        return fit_predict_hw(series, steps=steps)


def combine_weighted_ensemble(preds_dict, mapes_dict):
    inv = {k: 1.0 / max(v, 0.25) for k, v in mapes_dict.items()}
    tot = sum(inv.values())
    weights = {k: inv[k] / tot for k in inv}
    mean = sum(weights[k] * preds_dict[k][0] for k in weights)
    low = sum(weights[k] * preds_dict[k][1] for k in weights)
    high = sum(weights[k] * preds_dict[k][2] for k in weights)
    return mean, np.maximum(low, 1.0), high, weights


def run_econometric_forecasting(live_diesel_price):
    if not os.path.exists(HIST_CSV):
        print(f"[WARN] {HIST_CSV} not found, skipping econometric step.")
        return None, None, None

    df = pd.read_csv(HIST_CSV)
    df, _ = ingest_external_monthly_data(df, live_diesel_price)
    df["date_dt"] = pd.to_datetime(df["date"])
    df = df.sort_values(["zone_en", "species_th", "date_dt"]).reset_index(drop=True)

    report_rows, ts_rows, new_log_rows, backtest_seed_rows = [], [], [], []
    groups = df.groupby(["zone_en", "zone_th", "species_th", "species_en"], sort=False)

    for (zone_en, zone_th, sp_th, sp_en), g_raw in groups:
        g_raw = g_raw.sort_values("date_dt").reset_index(drop=True)
        latest_dt = g_raw["date_dt"].iloc[-1]
        latest_date_str = latest_dt.strftime("%Y-%m-%d")
        latest_price = float(g_raw["price_thb_kg"].iloc[-1])
        data_source = str(g_raw["data_source"].iloc[-1])
        r_val, p_val = safe_pearsonr(g_raw["yield_tons"].values.astype(float), g_raw["price_thb_kg"].values.astype(float))
        corr_sig = "Significant (p < 0.05)" if p_val < 0.05 else "Not Significant (p >= 0.05)"
        r_diesel, _ = safe_pearsonr(g_raw["diesel_price_thb"].values.astype(float), g_raw["price_thb_kg"].values.astype(float))
        g = regularize_monthly_group(g_raw, zone_en)
        prices = g["price_thb_kg"].values.astype(float)
        yields = g["yield_tons"].values.astype(float)
        diesel = g["diesel_price_thb"].values.astype(float)
        months = g["month"].values.astype(int)
        exog_all = extract_exog_matrix(g)

        r_lag1, _ = safe_pearsonr(yields[:-1], prices[1:]) if len(prices) > 3 else (0.0, 1.0)
        r_lag2, _ = safe_pearsonr(yields[:-2], prices[2:]) if len(prices) > 4 else (0.0, 1.0)
        lag_scores = {"Lag 0": abs(r_val), "Lag 1": abs(r_lag1), "Lag 2": abs(r_lag2)}
        best_lag = max(lag_scores, key=lag_scores.get)

        try:
            if len(prices) >= 8 and np.std(prices) > 1e-12:
                adf_res = adfuller(prices, autolag="AIC")
                adf_stat, adf_pval = float(adf_res[0]), float(adf_res[1])
            else:
                adf_stat, adf_pval = -2.5, 0.10
        except Exception:
            adf_stat, adf_pval = -2.5, 0.10
        stationarity = "Stationary at Level I(0)" if adf_pval < 0.05 else "Stationary at 1st Diff I(1)"

        if len(prices) < 6:
            print(f"[WARN] Skipping {zone_en}/{sp_th}: insufficient observations ({len(prices)} < 6).")
            continue
        holdout = min(6, max(2, len(prices) // 4))
        train_p, test_p = prices[:-holdout], prices[-holdout:]
        train_m = months[:-holdout]
        exog_tr, exog_val = exog_all[:-holdout], exog_all[-holdout:]

        p_sx_val, sx_lo_val, sx_hi_val = fit_predict_sarimax(train_p, exog_tr, exog_val, steps=holdout)
        p_hw_val, hw_lo_val, hw_hi_val = fit_predict_hw(train_p, steps=holdout)
        p_rf_val, rf_lo_val, rf_hi_val = fit_predict_rf_exog(train_p, train_m, exog_tr, exog_val, steps=holdout)

        mape_sx = round(calc_mape(test_p, p_sx_val), 2)
        mape_hw = round(calc_mape(test_p, p_hw_val), 2)
        mape_rf = round(calc_mape(test_p, p_rf_val), 2)

        val_preds = {
            "SARIMAX (Exog)": (p_sx_val, sx_lo_val, sx_hi_val),
            "Holt-Winters": (p_hw_val, hw_lo_val, hw_hi_val),
            "Random Forest (Exog)": (p_rf_val, rf_lo_val, rf_hi_val),
        }
        base_mapes = {"SARIMAX (Exog)": mape_sx, "Holt-Winters": mape_hw, "Random Forest (Exog)": mape_rf}
        p_ens_val, ens_lo_val, ens_hi_val, _ = combine_weighted_ensemble(val_preds, base_mapes)
        mape_ens = round(calc_mape(test_p, p_ens_val), 2)

        all_mapes = {**base_mapes, "Weighted Ensemble": mape_ens}
        best_model = min(all_mapes, key=all_mapes.get)
        best_mape = all_mapes[best_model]

        val_winner_tuple = val_preds.get(best_model, (p_ens_val, ens_lo_val, ens_hi_val))
        for k in range(holdout):
            if not bool(g["_is_observed"].iloc[-holdout + k]):
                continue
            t_dt_str = g["date_dt"].iloc[-holdout + k].strftime("%Y-%m-%d")
            r_dt_str = g["date_dt"].iloc[-holdout - 1].strftime("%Y-%m-%d")
            fc_v = round(float(val_winner_tuple[0][k]), 2)
            lo_v = round(float(val_winner_tuple[1][k]), 2)
            hi_v = round(float(val_winner_tuple[2][k]), 2)
            act_v = round(float(test_p[k]), 2)
            abs_err = round(abs(fc_v - act_v), 2)
            ape = round((abs_err / act_v) * 100.0, 2) if act_v > 0 else np.nan
            backtest_seed_rows.append({
                "run_date": f"Backtest-{r_dt_str}",
                "target_date": t_dt_str,
                "zone_en": zone_en,
                "zone_th": zone_th,
                "species_th": sp_th,
                "species_en": sp_en,
                "best_model": best_model,
                "forecast_price_thb": fc_v,
                "lower_95_thb": lo_v,
                "upper_95_thb": hi_v,
                "actual_price_thb": act_v,
                "abs_error_thb": abs_err,
                "ape_pct": ape,
            })

        exog_fut = build_future_exog(g, zone_en, steps=6, live_diesel=live_diesel_price)
        f_sx = fit_predict_sarimax(prices, exog_all, exog_fut, steps=6)
        f_hw = fit_predict_hw(prices, steps=6)
        f_rf = fit_predict_rf_exog(prices, months, exog_all, exog_fut, steps=6)
        f_ens_m, f_ens_l, f_ens_h, _ = combine_weighted_ensemble(
            {"SARIMAX (Exog)": f_sx, "Holt-Winters": f_hw, "Random Forest (Exog)": f_rf},
            base_mapes,
        )

        if best_model == "SARIMAX (Exog)":
            fc_mean, fc_low, fc_high = f_sx
        elif best_model == "Holt-Winters":
            fc_mean, fc_low, fc_high = f_hw
        elif best_model == "Random Forest (Exog)":
            fc_mean, fc_low, fc_high = f_rf
        else:
            fc_mean, fc_low, fc_high = f_ens_m, f_ens_l, f_ens_h

        next_fc = round(float(fc_mean[0]), 2)
        next_low = round(float(fc_low[0]), 2)
        next_high = round(float(fc_high[0]), 2)
        chg_pct = round(((next_fc - latest_price) / latest_price) * 100.0, 2) if latest_price > 0 else 0.0

        lag_desc = "ราคาตอบสนองต่อปริมาณจับแบบเดือนเดียวกันทันที" if best_lag == "Lag 0" else f"ราคาตอบสนองเหลื่อมเวลา {best_lag}"
        if chg_pct <= -2.0:
            advisory = f"✅ [{zone_th}] ผลผลิตออกสู่ตลาดมากขึ้น ราคาคาดว่าจะลดลง {chg_pct:.1f}% เหมาะแก่การชะลอซื้อหรือจัดซื้อช่วงปลายเดือน"
        elif chg_pct >= 2.0:
            advisory = f"⚠️ [{zone_th}] อุปทานตึงตัว/ต้นทุนน้ำมันกดดัน ราคาคาดว่าจะปรับขึ้น +{chg_pct:.1f}% แนะนำล็อกสต็อกล่วงหน้า"
        else:
            advisory = f"ℹ️ [{zone_th}] ราคาทรงตัว ({chg_pct:+.1f}%) {lag_desc} แนะนำทยอยจัดซื้อตามรอบใช้งาน"

        report_rows.append({
            "zone_en": zone_en,
            "zone_th": zone_th,
            "species_th": sp_th,
            "species_en": sp_en,
            "latest_date": latest_date_str,
            "latest_price_thb": round(latest_price, 2),
            "next_month_forecast_thb": next_fc,
            "lower_95_thb": next_low,
            "upper_95_thb": next_high,
            "expected_change_pct": chg_pct,
            "yield_price_corr": round(float(r_val), 4),
            "corr_pvalue": round(float(p_val), 6),
            "corr_significance": corr_sig,
            "adf_stat": round(adf_stat, 4),
            "adf_pvalue": round(adf_pval, 4),
            "stationarity_status": stationarity,
            "corr_lag1": round(float(r_lag1), 4),
            "corr_lag2": round(float(r_lag2), 4),
            "best_lag": best_lag,
            "diesel_price_corr": round(float(r_diesel), 4),
            "sarima_mape_pct": mape_sx,
            "hw_mape_pct": mape_hw,
            "rf_mape_pct": mape_rf,
            "ensemble_mape_pct": mape_ens,
            "best_model": best_model,
            "model_mape_pct": best_mape,
            "advisory_insight": advisory,
            "data_source": data_source,
        })

        for step_idx in range(6):
            target_dt = (latest_dt + pd.DateOffset(months=step_idx + 1)).strftime("%Y-%m-%d")
            ts_rows.append({
                "date": target_dt,
                "zone_en": zone_en,
                "zone_th": zone_th,
                "species_th": sp_th,
                "species_en": sp_en,
                "forecast_price_thb": round(float(fc_mean[step_idx]), 2),
                "lower_95_thb": round(float(fc_low[step_idx]), 2),
                "upper_95_thb": round(float(fc_high[step_idx]), 2),
                "best_model": best_model,
            })

        target_next_dt = (latest_dt + pd.DateOffset(months=1)).strftime("%Y-%m-%d")
        new_log_rows.append({
            "run_date": TODAY_STR,
            "target_date": target_next_dt,
            "zone_en": zone_en,
            "zone_th": zone_th,
            "species_th": sp_th,
            "species_en": sp_en,
            "best_model": best_model,
            "forecast_price_thb": next_fc,
            "lower_95_thb": next_low,
            "upper_95_thb": next_high,
            "actual_price_thb": np.nan,
            "abs_error_thb": np.nan,
            "ape_pct": np.nan,
        })

    df_report = pd.DataFrame(report_rows)
    df_ts = pd.DataFrame(ts_rows)
    df_report.to_csv(REPORT_CSV, index=False, encoding="utf-8-sig")
    df_ts.to_csv(TIMESERIES_CSV, index=False, encoding="utf-8-sig")

    df_log = reconcile_history_log(df, new_log_rows, backtest_seed_rows)
    render_forecast_chart(df, df_report, df_ts)
    return df_report, df_ts, df_log


def reconcile_history_log(df_hist, new_log_rows, backtest_seed_rows):
    frames = []
    if os.path.exists(HISTORY_LOG_CSV):
        try:
            frames.append(pd.read_csv(HISTORY_LOG_CSV))
        except Exception:
            pass
    frames.append(pd.DataFrame(backtest_seed_rows))
    frames.append(pd.DataFrame(new_log_rows))
    combined = pd.concat(frames, ignore_index=True)

    actual_lookup = {
        (str(r["date"]), str(r["zone_en"]), str(r["species_th"])): float(r["price_thb_kg"])
        for _, r in df_hist.iterrows()
    }
    for idx, row in combined.iterrows():
        key = (str(row["target_date"]), str(row["zone_en"]), str(row["species_th"]))
        if key in actual_lookup:
            act = round(actual_lookup[key], 2)
            fc = float(row["forecast_price_thb"])
            err = round(abs(fc - act), 2)
            ape = round((err / act) * 100.0, 2) if act > 0 else np.nan
            combined.at[idx, "actual_price_thb"] = act
            combined.at[idx, "abs_error_thb"] = err
            combined.at[idx, "ape_pct"] = ape

    reconciled = combined[combined["actual_price_thb"].notna()].copy()
    is_bt = reconciled["run_date"].astype(str).str.startswith("Backtest-")
    if is_bt.any():
        bt_latest_per_pair = (
            reconciled[is_bt]
            .groupby(["zone_en", "species_th"])["run_date"]
            .transform("max")
        )
        keep_bt_idx = bt_latest_per_pair[reconciled.loc[is_bt, "run_date"] == bt_latest_per_pair].index
        reconciled = reconciled[(~is_bt) | (reconciled.index.isin(keep_bt_idx))]
    reconciled = reconciled.drop_duplicates(
        subset=["run_date", "target_date", "zone_en", "species_th"], keep="last"
    )
    pending = combined[combined["actual_price_thb"].isna()].sort_values("run_date").drop_duplicates(
        subset=["target_date", "zone_en", "species_th"], keep="last"
    )
    final_df = pd.concat([reconciled, pending], ignore_index=True)
    final_df = final_df.sort_values(["target_date", "zone_en", "species_th", "run_date"]).reset_index(drop=True)
    final_df.to_csv(HISTORY_LOG_CSV, index=False, encoding="utf-8-sig")
    return final_df


def render_forecast_chart(df_hist, df_report, df_ts):
    nat_species = [
        ("Banana Shrimp", "กุ้งแชบ๊วย"),
        ("Blue Swimming Crab", "ปูม้า"),
        ("Indo-Pacific Mackerel", "ปลาทู"),
        ("Spanish Mackerel", "ปลาอินทรี"),
        ("Squid", "ปลาหมึกกล้วย"),
        ("Threadfin Bream", "ปลาทรายแดง"),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(16, 14), dpi=150)
    fig.suptitle(
        "Automated Capture Fishery Price Forecast v4.3 (Exog+ClosedSeason SARIMAX / HW / RF / Ensemble • 95% CI)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    for idx, (sp_en, sp_th) in enumerate(nat_species):
        ax = axes[idx // 2, idx % 2]
        h_sub = df_hist[(df_hist["zone_en"] == "ALL") & (df_hist["species_en"] == sp_en)].tail(18).copy()
        r_df = df_report[(df_report["zone_en"] == "ALL") & (df_report["species_en"] == sp_en)]
        t_sub = df_ts[(df_ts["zone_en"] == "ALL") & (df_ts["species_en"] == sp_en)].copy()
        if h_sub.empty or r_df.empty or t_sub.empty:
            ax.text(0.5, 0.5, f"No National (ALL) Data for {sp_en}", ha="center", va="center", fontsize=10, color="#64748b")
            ax.set_title(f"{sp_en} (National) | Data Unavailable", fontsize=10.5, fontweight="bold")
            continue
        r_sub = r_df.iloc[0]

        h_dates = pd.to_datetime(h_sub["date"])
        h_prices = h_sub["price_thb_kg"].values
        f_dates = pd.concat([pd.Series([h_dates.iloc[-1]]), pd.to_datetime(t_sub["date"])]).reset_index(drop=True)
        f_prices = np.concatenate([[h_prices[-1]], t_sub["forecast_price_thb"].values])
        f_low = np.concatenate([[h_prices[-1]], t_sub["lower_95_thb"].values])
        f_high = np.concatenate([[h_prices[-1]], t_sub["upper_95_thb"].values])

        ax.plot(h_dates, h_prices, marker="o", markersize=4.5, linewidth=2, color="#0f294a", label="Historical Price (THB/kg)")
        ax.plot(f_dates, f_prices, marker="s", markersize=4.5, linestyle="--", linewidth=2.2, color="#d97706", label=f"Forecast ({r_sub['best_model']})")
        ax.fill_between(f_dates, f_low, f_high, color="#f59e0b", alpha=0.25, label="95% Confidence Interval")
        ax.axvline(h_dates.iloc[-1], color="#94a3b8", linestyle=":", linewidth=1.2)
        next_val = r_sub["next_month_forecast_thb"]
        ax.annotate(
            f"Next: {next_val:.1f}",
            xy=(f_dates.iloc[1], next_val),
            xytext=(12, 6),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            color="#b45309",
            bbox=dict(boxstyle="round,pad=0.25", fc="#fef3c7", ec="#f59e0b", lw=1),
        )
        ax.set_title(f"{sp_en} (National) | Best: {r_sub['best_model']} (MAPE: {r_sub['model_mape_pct']:.2f}%)", fontsize=10.5, fontweight="bold")
        ax.set_ylabel("Price (THB/kg)", fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="upper left", fontsize=8)
        ax.tick_params(axis="x", labelsize=8.5)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(CHART_PNG, dpi=150)
    plt.close(fig)


def _http_get_json(url, user_agent="OceanPulseThai/4.3", timeout=8, retries=3):
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": user_agent})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            last_err = e
            if attempt < retries:
                time.sleep(1.0)
    raise last_err


def classify_boat_safety(wave_m, wind_kmh):
    """Classify Go/No-Go sailing safety for small coastal boats vs commercial vessels."""
    if wave_m >= 1.5 or wind_kmh >= 30.0:
        small = {"code": "NO-GO", "label": "งดออกเรือ", "color": "rose"}
    elif wave_m >= 1.0 or wind_kmh >= 20.0:
        small = {"code": "CAUTION", "label": "ระมัดระวัง", "color": "amber"}
    else:
        small = {"code": "GO", "label": "ออกเรือได้", "color": "emerald"}

    if wave_m >= 2.5 or wind_kmh >= 48.0:
        comm = {"code": "NO-GO", "label": "เสี่ยงสูง", "color": "rose"}
    elif wave_m >= 1.8 or wind_kmh >= 35.0:
        comm = {"code": "CAUTION", "label": "เฝ้าระวัง", "color": "amber"}
    else:
        comm = {"code": "GO", "label": "เดินเรือปกติ", "color": "emerald"}
    return small, comm


def compute_moon_phase_calendar(base_dt=None, days=7):
    """Compute Thai lunar phase (ข้างขึ้น-ข้างแรม) & squid light-luring suitability."""
    if base_dt is None:
        base_dt = NOW_BKK
    synodic = 29.53058867
    ref_epoch = datetime(2000, 1, 6, 18, 14, tzinfo=timezone.utc)
    thai_weekdays = ["จ.", "อ.", "พ.", "พฤ.", "ศ.", "ส.", "อา."]
    cal = []
    for offset in range(days):
        dt = base_dt + timedelta(days=offset)
        dt_utc = dt.astimezone(timezone.utc)
        age = ((dt_utc - ref_epoch).total_seconds() / 86400.0) % synodic
        phase_frac = age / synodic
        illum = round((1.0 - math.cos(2.0 * math.pi * phase_frac)) * 50.0, 1)
        lunar_day = int(round(age)) % 30

        if age < 1.2 or age >= 28.3:
            emoji = "🌑"
            phase_th = "เดือนมืด (แรม 15 ค่ำ)"
        elif age < 6.4:
            emoji = "🌒"
            phase_th = f"ขึ้น {max(1, min(7, int(round(age))))} ค่ำ"
        elif age < 8.4:
            emoji = "🌓"
            phase_th = "ขึ้น 8 ค่ำ"
        elif age < 13.8:
            emoji = "🌔"
            phase_th = f"ขึ้น {max(9, min(14, int(round(age))))} ค่ำ"
        elif age < 15.8:
            emoji = "🌕"
            phase_th = "วันเพ็ญ (ขึ้น 15 ค่ำ)"
        elif age < 21.1:
            emoji = "🌖"
            phase_th = f"แรม {max(1, min(7, int(round(age - 14.8))))} ค่ำ"
        elif age < 23.1:
            emoji = "🌗"
            phase_th = "แรม 8 ค่ำ"
        else:
            emoji = "🌘"
            phase_th = f"แรม {max(9, min(14, int(round(age - 14.8))))} ค่ำ"

        if illum <= 25.0:
            squid_score = "ดีเยี่ยม (เดือนมืด)"
            squid_level = "high"
            squid_advice = "น้ำมืดสนิท แสงไฟล่อหมึกทำงานเต็มประสิทธิภาพ เหมาะออกเรือไดหมึกมากที่สุด"
        elif illum <= 65.0:
            squid_score = "ปานกลาง"
            squid_level = "medium"
            squid_advice = "แสงจันทร์ปานกลาง ออกเรือไดหมึกได้ตามปกติ แนะนำเน้นช่วงก่อนจันทร์ขึ้นหรือหลังจันทร์ตก"
        else:
            squid_score = "ต่ำ (เดือนหงาย)"
            squid_level = "low"
            squid_advice = "แสงจันทร์สว่างมาก หมึกกระจายตัวไม่ค่อยเข้าไฟ เรือไดหมึกมักจับได้น้อย อุปทานอาจตึงตัว"

        cal.append({
            "date": dt.strftime("%Y-%m-%d"),
            "day_short": f"{thai_weekdays[dt.weekday()]} {dt.strftime('%d/%m')}",
            "lunar_age_days": round(age, 1),
            "lunar_day": lunar_day,
            "illumination_pct": illum,
            "emoji": emoji,
            "phase_th": phase_th,
            "squid_score": squid_score,
            "squid_level": squid_level,
            "squid_advice": squid_advice,
        })
    return {"today": cal[0], "days_7d": cal}


def compute_price_elasticities(df_hist=None):
    """Estimate bounded empirical supply & diesel price elasticities per (zone, species) for What-If Simulator."""
    if df_hist is None and os.path.exists(HIST_CSV):
        try:
            df_hist = pd.read_csv(HIST_CSV)
        except Exception:
            df_hist = None
    if df_hist is None or df_hist.empty:
        return {}

    elasticities = {}
    for (zone_en, sp_th), g in df_hist.groupby(["zone_en", "species_th"]):
        g_clean = g.dropna(subset=["price_thb_kg", "yield_tons", "diesel_price_thb"]).copy()
        g_clean = g_clean[(g_clean["price_thb_kg"] > 0) & (g_clean["yield_tons"] > 0)]
        y_el, d_pct_per_thb = -0.25, 0.012
        if len(g_clean) >= 12:
            try:
                log_p = np.log(g_clean["price_thb_kg"].values.astype(float))
                log_q = np.log(g_clean["yield_tons"].values.astype(float))
                dsl = g_clean["diesel_price_thb"].values.astype(float)
                closed = g_clean["is_closed_season"].values.astype(float) if "is_closed_season" in g_clean.columns else np.zeros(len(g_clean))
                X = np.column_stack([np.ones(len(g_clean)), log_q, dsl, closed])
                # Ridge-stabilized OLS to prevent collinearity spikes
                reg = np.diag([0.0, 0.5, 0.5, 0.5])
                beta = np.linalg.lstsq(X.T @ X + reg, X.T @ log_p, rcond=None)[0]
                raw_y = float(beta[1])
                raw_d = float(beta[2])
                if np.isfinite(raw_y):
                    y_el = float(np.clip(raw_y, -0.75, -0.05)) if raw_y < 0 else float(np.clip(raw_y, -0.75, 0.15))
                if np.isfinite(raw_d):
                    d_pct_per_thb = float(np.clip(raw_d, 0.002, 0.030))
            except Exception:
                pass
        elasticities[f"{zone_en}|{sp_th}"] = {
            "yield_elasticity": round(y_el, 4),
            "diesel_pct_per_thb": round(d_pct_per_thb, 4),
            "n_obs": int(len(g_clean)),
        }
    return elasticities


def fetch_marine_weather(retries=3):
    hubs = [
        {"province": "สมุทรสาคร", "zone_en": "UPPER_GULF", "lat": 13.45, "lon": 100.28},
        {"province": "ตราด", "zone_en": "EASTERN_GULF", "lat": 12.18, "lon": 102.48},
        {"province": "สุราษฎร์ธานี", "zone_en": "CENTRAL_LOWER_GULF", "lat": 9.25, "lon": 99.45},
        {"province": "สงขลา", "zone_en": "CENTRAL_LOWER_GULF", "lat": 7.22, "lon": 100.62},
        {"province": "ภูเก็ต", "zone_en": "ANDAMAN", "lat": 7.88, "lon": 98.35},
    ]
    results = []
    for h in hubs:
        wave_h, wave_p, sst_c, wind_k = 0.8, 5.2, 29.2, 14.0
        wave_live, wind_live, sst_live = False, False, False
        daily_dates, daily_waves, daily_periods, daily_winds = [], [], [], []

        try:
            url = (
                f"https://marine-api.open-meteo.com/v1/marine?latitude={h['lat']}&longitude={h['lon']}"
                f"&current=wave_height,wave_period,sea_surface_temperature"
                f"&daily=wave_height_max,wave_period_max&forecast_days=7&timezone=Asia%2FBangkok"
            )
            m_data = _http_get_json(url, timeout=9, retries=retries)
            cur = m_data.get("current", {})
            if cur.get("wave_height") is not None:
                wave_h = round(float(cur["wave_height"]), 2)
                wave_live = True
            if cur.get("wave_period") is not None:
                wave_p = round(float(cur["wave_period"]), 1)
            if cur.get("sea_surface_temperature") is not None:
                sst_c = round(float(cur["sea_surface_temperature"]), 1)
                sst_live = True
            daily = m_data.get("daily", {})
            daily_dates = daily.get("time", [])[:7]
            daily_waves = daily.get("wave_height_max", [])[:7]
            daily_periods = daily.get("wave_period_max", [])[:7]
        except Exception as e:
            print(f"[WARN] Open-Meteo marine 7d/SST failed for {h['province']} after {retries} attempts: {e}")

        try:
            w_url = (
                f"https://api.open-meteo.com/v1/forecast?latitude={h['lat']}&longitude={h['lon']}"
                f"&current=wind_speed_10m&daily=wind_speed_10m_max&forecast_days=7&timezone=Asia%2FBangkok"
            )
            w_data = _http_get_json(w_url, timeout=9, retries=retries)
            cur = w_data.get("current", {})
            if cur.get("wind_speed_10m") is not None:
                wind_k = round(float(cur["wind_speed_10m"]), 1)
                wind_live = True
            w_daily = w_data.get("daily", {})
            if not daily_dates:
                daily_dates = w_daily.get("time", [])[:7]
            daily_winds = w_daily.get("wind_speed_10m_max", [])[:7]
        except Exception as e:
            print(f"[WARN] Open-Meteo wind 7d failed for {h['province']} after {retries} attempts: {e}")

        small_st, comm_st = classify_boat_safety(wave_h, wind_k)
        forecast_7d = []
        for idx in range(7):
            d_str = daily_dates[idx] if idx < len(daily_dates) else (NOW_BKK + timedelta(days=idx)).strftime("%Y-%m-%d")
            dw = round(float(daily_waves[idx]), 2) if (idx < len(daily_waves) and daily_waves[idx] is not None) else wave_h
            dp = round(float(daily_periods[idx]), 1) if (idx < len(daily_periods) and daily_periods[idx] is not None) else wave_p
            dwind = round(float(daily_winds[idx]), 1) if (idx < len(daily_winds) and daily_winds[idx] is not None) else wind_k
            d_small, d_comm = classify_boat_safety(dw, dwind)
            forecast_7d.append({
                "date": d_str,
                "wave_max_m": dw,
                "wave_period_s": dp,
                "wind_max_kmh": dwind,
                "small_boat": d_small,
                "commercial_boat": d_comm,
                "is_live": bool(wave_live and wind_live),
            })

        results.append({
            "province": h["province"],
            "zone_en": h["zone_en"],
            "wave_height_m": wave_h,
            "wave_period_s": wave_p,
            "sst_c": sst_c,
            "sst_is_live": sst_live,
            "wind_kmh": wind_k,
            "wave_is_live": wave_live,
            "wind_is_live": wind_live,
            "is_live": bool(wave_live and wind_live),
            "small_boat": small_st,
            "commercial_boat": comm_st,
            "forecast_7d": forecast_7d,
        })
    return results


def fetch_rss_news(retries=2):
    queries = [
        "ประมง สัตว์น้ำ ทะเลไทย",
        "ราคากุ้ง ปลาทู กรมประมง",
        "ประมงไทย สัตว์น้ำเศรษฐกิจ",
    ]
    items, seen = [], set()
    for q in queries:
        url = f"https://news.google.com/rss/search?q={urllib.parse.quote(q)}&hl=th&gl=TH&ceid=TH:th"
        fetched = False
        for attempt in range(1, retries + 1):
            try:
                req = urllib.request.Request(
                    url,
                    headers={
                        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
                        "Accept-Language": "th-TH,th;q=0.9,en;q=0.8",
                    },
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    root = ET.fromstring(resp.read())
                    for item in root.findall(".//item")[:8]:
                        raw_title = (item.findtext("title") or "").strip()
                        clean_title = re.sub(r"\s+-\s+[^-]+$", "", raw_title).strip()
                        if not clean_title or clean_title in seen:
                            continue
                        seen.add(clean_title)
                        source_el = item.find("source")
                        items.append({
                            "title": clean_title,
                            "url": (item.findtext("link") or "").strip(),
                            "source": source_el.text.strip() if source_el is not None and source_el.text else "ข่าวประมง",
                            "published": (item.findtext("pubDate") or TODAY_STR).strip(),
                            "is_live": True,
                        })
                    fetched = True
                    break
            except Exception as e:
                print(f"[WARN] RSS fetch attempt {attempt}/{retries} failed ({q}): {e}")
                if attempt < retries:
                    time.sleep(1.0)
        if not fetched:
            continue
    if items:
        return items[:12], True
    print("[WARN] All RSS news feeds unavailable; fallback headlines will be tagged with news_is_live=False.")
    return [], False


def detect_province(text):
    for prov in PROVINCE_COORDS:
        if prov in text:
            return prov
    alias_map = [
        ("สุราษฎร์ธานี", ["อ่าวบ้านดอน", "สมุย", "พะงัน", "ดอนสัก", "สุราษฎร์"]),
        ("สมุทรสงคราม", ["แม่กลอง", "ดอนหอยหลอด"]),
        ("สมุทรสาคร", ["มหาชัย", "ท่าฉลอม"]),
        ("ชลบุรี", ["อ่างศิลา", "แสมสาร", "พัทยา", "ศรีราชา"]),
        ("ระยอง", ["บ้านเพ", "ปากน้ำประแส"]),
        ("ประจวบคีรีขันธ์", ["ประจวบ", "ปราณบุรี", "คลองวาฬ", "หัวหิน"]),
        ("นครศรีธรรมราช", ["ปากพนัง", "ขนอม", "นครศรี"]),
        ("สงขลา", ["ทะเลสาบสงขลา", "หาดใหญ่"]),
        ("ภูเก็ต", ["ป่าตอง", "ราไวย์"]),
        ("กระบี่", ["ลันตา", "อ่าวนาง"]),
        ("ตรัง", ["กันตัง"]),
        ("สตูล", ["ปากบารา", "หลีเป๊ะ"]),
    ]
    for prov, kws in alias_map:
        if any(k in text for k in kws):
            return prov
    return "ภาพรวมประเทศ"


def classify_category(text):
    if any(k in text for k in ["พายุ", "คลื่น", "มรสุม", "น้ำท่วม", "เตือนภัย", "ปิดอ่าว", "สารตกค้าง", "แคดเมียม"]):
        return "เตือนภัย & สภาพอากาศ"
    if any(k in text for k in ["ราคา", "ส่งออก", "ตลาด", "กุ้ง", "รับซื้อ", "ต้นทุน"]):
        return "ตลาด & ราคาสัตว์น้ำ"
    if any(k in text for k in ["กรมประมง", "กฎหมาย", "อนุรักษ์", "ปล่อยพันธุ์", "ธนาคารปู", "ตรวจสอบ"]):
        return "นโยบาย & อนุรักษ์"
    return "ความเคลื่อนไหวชาวเล"


def build_cafe_dialogue(top_news_title, sea_mood_label, top_forecast_note):
    return [
        {"speaker": "ไต๋เข้ม", "role": "กัปตันเรืออวนลาก 30 ปี", "avatar": "🧔🏽‍♂️", "side": "left",
         "text": f"เช้านี้จิบกาแฟดูเรดาร์แล้ว สภาพทะเล '{sea_mood_label}' ส่วนข่าว '{top_news_title}' นี่วงการเรือคุยกันให้แซ่ดเลย!"},
        {"speaker": "ดร.น้ำ", "role": "นักวิจัย & โมเดล SARIMAX/Ensemble", "avatar": "👩🏻‍🔬", "side": "right",
         "text": f"โมเดลเวอร์ชัน 4.3 ที่คุมกรอบความผันผวนราคาน้ำมันดีเซลและฤดูปิดอ่าวชี้ว่า {top_forecast_note} ลองใช้เครื่องคำนวณต้นทุนจัดซื้อด้านบนเทียบกำไร-ความเสี่ยงได้เลยค่ะ"},
        {"speaker": "เจ๊หมวย", "role": "เถ้าแก่เนี้ยแพปลารายใหญ่", "avatar": "👩🏻‍💼", "side": "left",
         "text": "ทางแพปลากำลังเช็กราคาหน้าท่าเทียบกับกราฟพยากรณ์ 6 เดือนและผล Backtesting อยู่พอดี ใครมีสัตว์น้ำไซส์สวยๆ เตรียมรับออเดอร์ได้เลย!"}
    ]


def build_daily_quiz(species):
    quizzes = [
        {
            "question": f"จากข้อมูลสัตว์น้ำเศรษฐกิจ '{species['name_th']}' ({species['sci_name']}) มีความลับทางธรรมชาติข้อใดที่ถูกต้อง?",
            "options": [
                species["secret_fact"][:78] + "...",
                "อาศัยอยู่ได้เฉพาะในน้ำจืดบนภูเขาสูงเท่านั้น",
                "สามารถบินเหนือผิวน้ำได้ไกลกว่า 5 กิโลเมตร",
                "จำศีลใต้ทรายนานติดต่อกัน 10 ปีโดยไม่กินอาหาร"
            ],
            "correct_index": 0,
            "explanation": species["secret_fact"],
            "xp_reward": 20
        },
        {
            "question": "ในระบบพยากรณ์เวอร์ชัน 4.3 ตัวแปรภายนอก (Exogenous Variables) ใดถูกนำมาใช้ร่วมทายราคาสัตว์น้ำในโมเดล SARIMAX และ Random Forest?",
            "options": [
                "ปริมาณสัตว์น้ำขึ้นท่า, ราคาน้ำมันดีเซล และช่วงฤดูปิดอ่าว",
                "ราคาทองคำแท่งในตลาดโลกเพียงอย่างเดียว",
                "อุณหภูมิห้องเย็นในทวีปยุโรป",
                "จำนวนเรือสำราญในทะเลเมดิเตอร์เรเนียน"
            ],
            "correct_index": 0,
            "explanation": "ระบบใช้ปริมาณจับ (yield_tons), ต้นทุนน้ำมันดีเซล (diesel_price_thb) และช่วงฤดูปิดอ่าว (is_closed_season) เป็นตัวแปรภายนอกพร้อมคุมกรอบ Z-score เพื่อความเสถียร",
            "xp_reward": 20
        }
    ]
    return quizzes[NOW_BKK.toordinal() % len(quizzes)]


def get_latest_price_date(df_report):
    """Determine latest actual historical price date from report or HIST_CSV."""
    latest_dt = None
    if df_report is not None and not df_report.empty and "latest_date" in df_report.columns:
        try:
            latest_dt = pd.to_datetime(df_report["latest_date"]).max()
        except Exception:
            latest_dt = None
    if latest_dt is None and os.path.exists(HIST_CSV):
        try:
            _df = pd.read_csv(HIST_CSV, usecols=["date"])
            if not _df.empty:
                latest_dt = pd.to_datetime(_df["date"]).max()
        except Exception:
            latest_dt = None
    return latest_dt


def run_ocean_pulse(df_report, live_diesel_price, diesel_source, diesel_is_live, run_mode):
    marine_weather = fetch_marine_weather()
    weather_live_count = sum(1 for m in marine_weather if m.get("is_live", False))
    weather_is_live = weather_live_count > 0
    waves = [m["wave_height_m"] for m in marine_weather] or [0.8]
    max_wave = round(float(max(waves)), 2)
    avg_wave = round(float(np.mean(waves)), 2)

    if max_wave >= 1.8:
        sea_mood = {
            "code": "monsoon_watch",
            "label": "คลื่นลมมีกำลังแรง • เฝ้าระวังเดินเรือ",
            "emoji": "🌊",
            "summary": f"คลื่นเฉลี่ย {avg_wave} เมตร สูงสุด {max_wave} เมตร เรือเล็กควรเพิ่มความระมัดระวังและเช็กเรดาร์ก่อนออกจากฝั่ง",
            "accent": "#f59e0b",
            "avg_wave_m": avg_wave,
            "max_wave_m": max_wave,
        }
    elif max_wave <= 0.9:
        sea_mood = {
            "code": "calm_vibrant",
            "label": "ทะเลเรียบคลื่นสงบ • ออกเรือคึกคัก",
            "emoji": "⛵",
            "summary": f"คลื่นเฉลี่ย {avg_wave} เมตร (สูงสุด {max_wave} เมตร) ทัศนวิสัยดีเยี่ยม เหมาะทั้งการออกเรือประมงชายฝั่งและการขนส่งสัตว์น้ำ",
            "accent": "#06b6d4",
            "avg_wave_m": avg_wave,
            "max_wave_m": max_wave,
        }
    else:
        sea_mood = {
            "code": "golden_harvest",
            "label": "ลมปานกลาง • น้ำเดินดีสัตว์น้ำชุก",
            "emoji": "🐟",
            "summary": f"คลื่นเฉลี่ย {avg_wave} เมตร (สูงสุด {max_wave} เมตร) กระแสน้ำหมุนเวียนดี ส่งผลบวกต่อสัตว์น้ำหน้าดินและสัตว์น้ำชายฝั่ง",
            "accent": "#10b981",
            "avg_wave_m": avg_wave,
            "max_wave_m": max_wave,
        }

    rss_items, news_is_live = fetch_rss_news()
    if not rss_items:
        news_is_live = False
        rss_items = [
            {"title": "ชาวประมงพื้นบ้านอ่าวบ้านดอนปลื้ม ธนาคารปูม้าดันยอดจับสัตว์น้ำชายฝั่งโตต่อเนื่อง", "url": "https://www4.fisheries.go.th/", "source": "ข้อมูลอ้างอิงสำรอง (เครือข่ายประมงพื้นบ้าน)", "published": TODAY_STR, "is_live": False},
            {"title": "ตลาดกุ้งแชบ๊วยและกุ้งทะเลส่งออกฟื้นตัว คู่ค้าเอเชียเร่งสั่งซื้อต่อเนื่อง", "url": "https://www4.fisheries.go.th/", "source": "ข้อมูลอ้างอิงสำรอง (ศูนย์ข้อมูลเศรษฐกิจสัตว์น้ำ)", "published": TODAY_STR, "is_live": False},
            {"title": "กรมประมงยกระดับระบบตรวจสอบย้อนกลับสัตว์น้ำดิจิทัล เพิ่มความเชื่อมั่นมาตรฐานสากล", "url": "https://www4.fisheries.go.th/", "source": "ข้อมูลอ้างอิงสำรอง (ข่าวสารกรมประมง)", "published": TODAY_STR, "is_live": False},
            {"title": "เช็กพิกัดปลาทูแม่กลองปลายฤดู ไต๋เรือเผยตัวอ้วนมันสมบูรณ์เต็มอ่าวไทยตอนบน", "url": "https://www4.fisheries.go.th/", "source": "ข้อมูลอ้างอิงสำรอง (สภากาแฟแพปลา)", "published": TODAY_STR, "is_live": False},
            {"title": "ชาวเรืออ่าวไทยฝั่งตะวันออกเตรียมพร้อมรับฤดูกาลปลาอินทรีชุกชุม ราคารับซื้อหน้าแพทรงตัวดี", "url": "https://www4.fisheries.go.th/", "source": "ข้อมูลอ้างอิงสำรอง (ข่าวประมงตะวันออก)", "published": TODAY_STR, "is_live": False},
            {"title": "ฝั่งอันดามันคลื่นสงบ เรือไดหมึกและอวนลอยปลาทรายแดงออกทำการประมงคึกคัก", "url": "https://www4.fisheries.go.th/", "source": "ข้อมูลอ้างอิงสำรอง (ข่าวทะเลอันดามัน)", "published": TODAY_STR, "is_live": False}
        ]

    enriched_news, all_text_blob = [], ""
    for idx, item in enumerate(rss_items):
        title = item["title"]
        all_text_blob += " " + title
        prov = detect_province(title)
        cat = classify_category(title)
        if prov in PROVINCE_COORDS:
            region_label = PROVINCE_COORDS[prov]["region"]
            zone_code = PROVINCE_COORDS[prov]["zone_en"]
        else:
            region_label = "ภาพรวมทั้งประเทศ"
            zone_code = "ALL"
        urgency = "high" if cat == "เตือนภัย & สภาพอากาศ" else ("medium" if idx < 3 else "normal")
        enriched_news.append({
            "id": f"news-{idx+1}", "title": title, "source": item["source"], "url": item["url"],
            "published": item["published"], "province": prov, "region": region_label,
            "zone_en": zone_code, "category": cat, "urgency": urgency,
            "is_live": bool(item.get("is_live", news_is_live)),
        })

    chosen_species = next((sp for sp in SPECIES_LORE_DB if any(kw in all_text_blob for kw in sp["keywords"])), None)
    if not chosen_species:
        chosen_species = SPECIES_LORE_DB[NOW_BKK.toordinal() % len(SPECIES_LORE_DB)]

    weather_by_prov = {w["province"]: w for w in marine_weather}
    weather_by_zone = {w["zone_en"]: w for w in marine_weather}
    province_pins = []
    for prov, meta in PROVINCE_COORDS.items():
        prov_news = [n for n in enriched_news if n["province"] == prov]
        w_info = weather_by_prov.get(prov) or weather_by_zone.get(meta["zone_en"]) or {"wave_height_m": 0.8, "wind_kmh": 14.0}
        is_closed_now = NOW_BKK.month in ZONE_META[meta["zone_en"]]["closed_months"]
        alert_level = "warning" if (any(n["urgency"] == "high" for n in prov_news) or w_info["wave_height_m"] >= 1.8) else ("hot" if len(prov_news) >= 1 else "normal")
        province_pins.append({
            "province": prov, "port": meta["port"], "region": meta["region"], "zone_en": meta["zone_en"],
            "lat": meta["lat"], "lon": meta["lon"], "x": meta["x"], "y": meta["y"],
            "wave_height_m": w_info["wave_height_m"], "wind_kmh": w_info["wind_kmh"],
            "is_closed_now": is_closed_now, "alert_level": alert_level, "news_count": len(prov_news),
            "headline": prov_news[0]["title"] if prov_news else f"{meta['port']} คลื่นสูง {w_info['wave_height_m']} ม. ลม {w_info['wind_kmh']} กม./ชม. เรือประมงทำการปกติ"
        })

    top_headline = enriched_news[0]["title"] if enriched_news else "ความเคลื่อนไหวประมงไทยวันนี้"
    top_forecast_note = "ราคาสัตว์น้ำเศรษฐกิจหลักเคลื่อนไหวตามฤดูกาล"
    if df_report is not None and not df_report.empty:
        nat_df = df_report[df_report["zone_en"] == "ALL"].copy()
        if not nat_df.empty:
            nat_df["abs_chg"] = nat_df["expected_change_pct"].abs()
            nat_top = nat_df.sort_values("abs_chg", ascending=False).iloc[0]
            top_forecast_note = (
                f"{nat_top['species_th']} ราคาล่าสุด {nat_top['latest_price_thb']:.2f} บ./กก. "
                f"พยากรณ์เดือนหน้า {nat_top['next_month_forecast_thb']:.2f} บ./กก. ({nat_top['expected_change_pct']:+.1f}%) "
                f"ด้วยโมเดล {nat_top['best_model']}"
            )

    cafe_dialogue = build_cafe_dialogue(top_headline, sea_mood["label"], top_forecast_note)
    daily_quiz = build_daily_quiz(chosen_species)
    latest_price_dt = get_latest_price_date(df_report)
    if latest_price_dt is not None:
        latest_price_date_str = latest_price_dt.strftime("%Y-%m-%d")
        data_lag_days = max(0, (NOW_BKK.date() - latest_price_dt.date()).days)
        data_lag_months = max(0, (NOW_BKK.year - latest_price_dt.year) * 12 + (NOW_BKK.month - latest_price_dt.month))
        is_data_stale = bool(data_lag_days > 45)
    else:
        latest_price_date_str = None
        data_lag_days = 999
        data_lag_months = 99
        is_data_stale = True

    audio_script = (
        f"สวัสดีครับ ขอต้อนรับเข้าสู่ ระบบพยากรณ์ราคาสัตว์น้ำและชีพจรทะเลไทย เวอร์ชัน 4.3 ประจำวันที่ {TODAY_STR} "
        f"สถานะทะเลวันนี้ {sea_mood['label']} {sea_mood['summary']} "
        f"ราคาน้ำมันดีเซลอ้างอิง {live_diesel_price} บาทต่อลิตร "
        f"สรุปผลพยากรณ์เด่น {top_forecast_note} ข่าวเด่นวันนี้ {top_headline} "
        f"และสัตว์น้ำเด่นประจำวันได้แก่ {chosen_species['name_th']} ขอให้ทุกท่านปลอดภัยครับ"
    )
    moon_calendar = compute_moon_phase_calendar(NOW_BKK, days=7)
    price_elasticities = compute_price_elasticities()
    closed_zones_payload = [{**cz, "active_now": NOW_BKK.month in cz["months"]} for cz in CLOSED_SEASON_ZONES]

    payload = {
        "meta": {
            "app_name": "FISHERY FORECAST & OCEAN PULSE THAI v4.3",
            "date": TODAY_STR,
            "updated_at": UPDATED_AT_STR,
            "run_mode": run_mode,
            "pipeline_version": "4.3-production",
            "live_diesel_thb": live_diesel_price,
            "diesel_source": diesel_source,
            "diesel_is_live": bool(diesel_is_live),
            "latest_price_date": latest_price_date_str,
            "data_lag_months": int(data_lag_months),
            "data_lag_days": int(data_lag_days),
            "is_data_stale": bool(is_data_stale),
            "weather_is_live": bool(weather_is_live),
            "weather_live_stations": f"{weather_live_count}/{len(marine_weather)}",
            "news_is_live": bool(news_is_live),
        },
        "sea_mood": sea_mood,
        "marine_weather": marine_weather,
        "closed_season_zones": closed_zones_payload,
        "moon_calendar": moon_calendar,
        "price_elasticities": price_elasticities,
        "curiosity_stories": DEFAULT_CURIOSITIES,
        "species_spotlight": chosen_species,
        "species_lore_catalog": SPECIES_LORE_DB,
        "fish_dock_cafe": {"topic": top_headline, "audio_script": audio_script, "messages": cafe_dialogue},
        "daily_quiz": daily_quiz,
        "radar_pins": province_pins,
        "news_feed": enriched_news
    }

    with open(NEWS_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return payload


def evaluate_and_send_alerts(df_report, news_payload, run_mode):
    webhook_url = os.environ.get("NOTIFY_WEBHOOK_URL", "").strip()
    force_notify = os.environ.get("FORCE_NOTIFY", "false").lower() == "true"
    alerts = []

    if news_payload:
        meta = news_payload.get("meta", {})
        if meta.get("is_data_stale"):
            alerts.append(
                f"🗓️ เตือนข้อมูลราคาล้าหลัง: ฐานข้อมูลล่าสุดหยุดอยู่ที่ {meta.get('latest_price_date', 'N/A')} "
                f"(ล้าหลัง {meta.get('data_lag_months', '?')} เดือน / {meta.get('data_lag_days', '?')} วัน > 45 วัน) "
                f"กรุณาอัปเดตข้อมูลรายเดือนผ่าน Google Sheets หรือ monthly_manual_updates.csv"
            )
        if meta.get("weather_is_live") is False:
            alerts.append("⚠️ แจ้งเตือนระบบ: ดึงคลื่นลมสดจาก Open-Meteo ไม่สำเร็จ (กำลังแสดงค่าสำรอง)")
        if meta.get("news_is_live") is False:
            alerts.append("⚠️ แจ้งเตือนระบบ: ดึงข่าวสดจาก RSS ไม่สำเร็จ (กำลังแสดงชุดข่าวสำรอง)")
        if meta.get("diesel_is_live") is False:
            alerts.append("⚠️ แจ้งเตือนระบบ: ดึงราคาน้ำมันดีเซลสดไม่สำเร็จ (กำลังใช้ราคาอ้างอิงย้อนหลัง)")

        for w in news_payload.get("marine_weather", []):
            if w.get("is_live", True) and w.get("wave_height_m", 0) >= 1.8:
                alerts.append(f"🌊 เตือนคลื่นสูง จ.{w['province']}: คลื่น {w['wave_height_m']} ม. ลม {w['wind_kmh']} กม./ชม.")

    if df_report is not None and not df_report.empty:
        for _, r in df_report[df_report["zone_en"] == "ALL"].iterrows():
            chg = float(r["expected_change_pct"])
            if chg >= 5.0:
                alerts.append(f"📈 เตือนราคาพุ่ง: {r['species_th']} คาดปรับขึ้น +{chg:.1f}% (จาก {r['latest_price_thb']:.1f} -> {r['next_month_forecast_thb']:.1f} บ./กก.)")
            elif chg <= -5.0:
                alerts.append(f"📉 โอกาสจัดซื้อ: {r['species_th']} คาดลดลง {chg:.1f}% (จาก {r['latest_price_thb']:.1f} -> {r['next_month_forecast_thb']:.1f} บ./กก.)")

    if not alerts and not force_notify:
        print("[ALERT] No critical thresholds breached.")
        return False

    header = f"🐟 แจ้งเตือนเรดาร์ประมงไทย v4.3 ({TODAY_STR} | โหมด: {run_mode})"
    body_lines = alerts if alerts else ["✅ ระบบรันสำเร็จตามปกติ ยังไม่พบสัญญาณเตือนภัยคลื่นสูงหรือราคาผันผวนเกิน ±5%"]
    full_msg = header + "\n" + "\n".join(body_lines)

    if not webhook_url:
        print("[ALERT] Triggers detected (NOTIFY_WEBHOOK_URL not configured):\n" + full_msg)
        return False

    try:
        if "discord.com/api/webhooks" in webhook_url or "discordapp.com/api/webhooks" in webhook_url:
            body = json.dumps({
                "username": "Ocean Pulse Fishery Bot",
                "embeds": [{"title": header, "description": "\n".join(body_lines), "color": 15105570 if alerts else 3066993, "footer": {"text": f"Updated: {UPDATED_AT_STR}"}}]
            }).encode("utf-8")
            req = urllib.request.Request(webhook_url, data=body, headers={"Content-Type": "application/json", "User-Agent": "FisheryBot/4.3"})
        elif "api.telegram.org/bot" in webhook_url:
            chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
            params = {"text": full_msg}
            if chat_id and "chat_id=" not in webhook_url:
                params["chat_id"] = chat_id
            req = urllib.request.Request(webhook_url, data=json.dumps(params).encode("utf-8"), headers={"Content-Type": "application/json"})
        elif "api.line.me" in webhook_url:
            line_token = os.environ.get("LINE_CHANNEL_TOKEN", "").strip()
            line_to = os.environ.get("LINE_USER_ID", "").strip()
            if not line_token or not line_to:
                print("[WARN] LINE Messaging API requires LINE_CHANNEL_TOKEN and LINE_USER_ID secrets.")
                return False
            body = json.dumps({
                "to": line_to,
                "messages": [{"type": "text", "text": full_msg[:4900]}]
            }).encode("utf-8")
            req = urllib.request.Request(
                webhook_url,
                data=body,
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {line_token}"}
            )
        else:
            body = json.dumps({"text": full_msg, "content": full_msg, "message": full_msg, "date": TODAY_STR, "mode": run_mode, "alerts": body_lines}).encode("utf-8")
            req = urllib.request.Request(webhook_url, data=body, headers={"Content-Type": "application/json", "User-Agent": "FisheryBot/4.3"})

        with urllib.request.urlopen(req, timeout=10) as resp:
            print(f"[ALERT] Webhook delivered (HTTP {resp.status}).")
            return True
    except Exception as e:
        print(f"[WARN] Webhook delivery failed: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Fishery Forecast & Ocean Pulse Unified Pipeline v4.3")
    parser.add_argument("--mode", choices=["full", "daily-pulse", "forecast-only"], default="full")
    args = parser.parse_args()

    fallback_diesel = 32.94
    if os.path.exists(HIST_CSV):
        try:
            _df = pd.read_csv(HIST_CSV, usecols=["date", "diesel_price_thb"]).dropna(subset=["date", "diesel_price_thb"])
            if not _df.empty:
                _df["_dt"] = pd.to_datetime(_df["date"], errors="coerce")
                _df = _df.dropna(subset=["_dt"]).sort_values("_dt")
                if not _df.empty:
                    fallback_diesel = float(_df["diesel_price_thb"].iloc[-1])
        except Exception:
            pass

    live_diesel, diesel_source, diesel_is_live = fetch_live_thai_diesel_price(fallback_diesel)
    print(f"[INFO] Mode={args.mode} | Diesel={live_diesel} THB/L ({diesel_source}, live={diesel_is_live})")

    df_report, news_payload = None, None
    if args.mode in ("full", "forecast-only"):
        df_report, _, _ = run_econometric_forecasting(live_diesel)
    elif os.path.exists(REPORT_CSV):
        df_report = pd.read_csv(REPORT_CSV)

    if args.mode in ("full", "daily-pulse"):
        news_payload = run_ocean_pulse(df_report, live_diesel, diesel_source, diesel_is_live, args.mode)

    evaluate_and_send_alerts(df_report, news_payload, args.mode)
    print(f"[OK] Pipeline v4.3 ({args.mode}) completed successfully.")


if __name__ == "__main__":
    main()
