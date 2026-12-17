#import modules
import os, json, time
from functools import lru_cache
import requests
from flask import Flask, jsonify, request, render_template
from dotenv import load_dotenv

load_dotenv()
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static"),
)

PRIMARY_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
FALLBACK_MODELS = [
    m.strip()
    for m in os.getenv(
        "GEMINI_FALLBACK_MODELS",
        "gemini-3.6-flash,gemini-3.8-flash",
    ).split(",")
    if m.strip()
]
MODELS = list(dict.fromkeys([PRIMARY_MODEL, *FALLBACK_MODELS]))

HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "5000"))

HOTSPOTS = {
    "القاهرة": [
        {"name": "وسط البلد / رمسيس", "lat": 30.055, "lon": 31.240, "temp": 38.4},
        {"name": "مدينة نصر", "lat": 30.056, "lon": 31.342, "temp": 37.9},
        {"name": "شبرا / الساحل", "lat": 30.082, "lon": 31.245, "temp": 37.6},
    ],
    "الإسكندرية": [
        {"name": "سموحة / محرم بك", "lat": 31.205, "lon": 29.950, "temp": 34.8},
        {"name": "العصافرة / المندرة", "lat": 31.275, "lon": 30.015, "temp": 34.2},
        {"name": "المنشية / بحري", "lat": 31.200, "lon": 29.885, "temp": 33.9},
    ],
    "المنصورة": [
        {"name": "وسط المنصورة", "lat": 31.041, "lon": 31.379, "temp": 36.7},
        {"name": "توريل / الجامعة", "lat": 31.036, "lon": 31.365, "temp": 36.2},
        {"name": "المشاية السفلية", "lat": 31.048, "lon": 31.388, "temp": 35.8},
    ],
    "أسيوط": [
        {"name": "وسط أسيوط", "lat": 27.180, "lon": 31.184, "temp": 41.2},
        {"name": "الوليدية", "lat": 27.196, "lon": 31.176, "temp": 40.5},
        {"name": "شرق أسيوط", "lat": 27.182, "lon": 31.210, "temp": 40.1},
    ],
    "الأقصر": [
        {"name": "وسط الأقصر", "lat": 25.687, "lon": 32.640, "temp": 42.6},
        {"name": "الكرنك", "lat": 25.718, "lon": 32.657, "temp": 42.1},
        {"name": "البر الغربي", "lat": 25.706, "lon": 32.601, "temp": 41.8},
    ],
    "أسوان": [
        {"name": "وسط أسوان", "lat": 24.089, "lon": 32.900, "temp": 43.4},
        {"name": "الكورنيش / الخزان", "lat": 24.035, "lon": 32.885, "temp": 42.7},
        {"name": "غرب النيل", "lat": 24.092, "lon": 32.875, "temp": 42.2},
    ],
}

def mean(a): return sum(a) / len(a)

def fit(p):
    mx, my = mean([x for x, _ in p]), mean([y for _, y in p])
    b = sum((x-mx)*(y-my) for x, y in p) / sum((x-mx)**2 for x, _ in p)
    return b, lambda x: my + b*(x-mx)

@lru_cache(maxsize=256)
def climate(lat, lon):
    r = requests.get("https://power.larc.nasa.gov/api/temporal/monthly/point", timeout=15, params={
        "parameters": "TS", "community": "RE", "latitude": lat, "longitude": lon,
        "start": 2001, "end": 2025, "format": "JSON"})
    r.raise_for_status()
    ts = r.json()["properties"]["parameter"]["TS"]
    pts = []
    for y in range(2001, 2026):
        v = [ts.get(f"{y}{m}", -999) for m in ("06", "07", "08")]
        if min(v) > -900: pts.append((y, round(mean(v), 2)))
    if len(pts) < 15: raise ValueError("not enough data")
    slope, f = fit(pts)
    train, test = pts[:-5], pts[-5:]
    _, t = fit(train)
    base = mean([v for _, v in train[-3:]])
    forecasts = {str(y): {"value": round(f(y), 2)} for y in range(2026, 2041)}
    return {"series": pts, "latest": pts[-1], "forecast2030": round(f(2030), 2),
            "forecasts": forecasts,
            "trendLine": [f(2001), f(2030)], "perDecade": round(slope*10, 2),
            "error": round(mean([abs(t(x)-v) for x, v in test]), 2),
            "baselineError": round(mean([abs(base-v) for _, v in test]), 2)}

def coords(src):
    lat, lon = round(float(src["lat"]), 3), round(float(src["lon"]), 3)
    if not (22 <= lat <= 32 and 24.5 <= lon <= 37): raise ValueError("outside Egypt")
    return lat, lon

def nearest_hotspot(lat, lon):
    best = None
    for city, rows in HOTSPOTS.items():
        for r in rows:
            d_km = (((lat - r["lat"]) * 111) ** 2 + ((lon - r["lon"]) * 96) ** 2) ** 0.5
            if d_km <= 3.0 and (best is None or d_km < best[0]):
                best = (d_km, city, r)
    return best

def gemini_generate(key, contents, system=None, timeout=25, retries=1):
    last_err = None
    for model in MODELS:
        body = {"contents": contents}
        if system:
            body["system_instruction"] = {"parts": [{"text": system}]}
        for attempt in range(retries):
            try:
                r = requests.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                    headers={"x-goog-api-key": key},
                    timeout=timeout,
                    json=body,
                )
                if r.status_code in (404, 429, 500, 502, 503, 504):
                    last_err = requests.HTTPError(
                        f"{r.status_code} ({model}): {r.text[:200]}", response=r
                    )
                    app.logger.warning("model %s returned %s (attempt %d)", model, r.status_code, attempt + 1)
                    if attempt + 1 < retries:
                        time.sleep(0.5 * (2 ** attempt))
                    continue
                r.raise_for_status()
                parts = r.json()["candidates"][0]["content"]["parts"]
                return "".join(p.get("text", "") for p in parts)
            except requests.RequestException as e:
                last_err = e
                app.logger.warning("model %s error (attempt %d): %s", model, attempt + 1, e)
                if attempt + 1 < retries:
                    time.sleep(0.5 * (2 ** attempt))
        app.logger.info("switching from model %s to next fallback", model)
    raise last_err or RuntimeError("All Gemini models failed")

@app.get("/")
def home(): return render_template("index.html")

@app.get("/api/climate")
def api_climate():
    try: return jsonify(climate(*coords(request.args)))
    except (KeyError, ValueError): return jsonify(error="اختار مكان جوه مصر فيه بيانات كافية."), 400
    except requests.RequestException: return jsonify(error="تعذر الاتصال بـ NASA، جرب تاني."), 502

@app.get("/api/hotspots")
def api_hotspots():
    city = (request.args.get("city") or "").strip()
    rows = HOTSPOTS.get(city)
    if not rows:
        return jsonify(error="المدينة دي مش متاحة في قايمة المناطق الساخنة."), 400
    return jsonify(rows)

@app.post("/api/analyze")
def analyze():
    key = os.getenv("GEMINI_API_KEY")
    if not key: return jsonify(error="مفتاح Gemini مش متضاف في ملف .env على السيرفر."), 500
    try:
        lat, lon = coords(request.get_json())
        data = climate(lat, lon)
        prompt = ("أنت خبير تخطيط حضري في مصر. اكتب بالعربي نص عادي بدون Markdown: ملخص للوضع ثم 4 حلول تبريد "
                  "موفرة للمياه. البيانات حرارة سطح صيفية من NASA POWER بدقة حوالي 50 كم، فلا تنسب نتائج لحي بعينه "
                  "ولا تخترع أرقاما. لو error أكبر من baselineError وضح أن التوقع ضعيف.\n"
                  f"الموقع: {lat},{lon}\n{json.dumps(data)}")
        text = gemini_generate(key, [{"parts": [{"text": prompt}]}], timeout=25, retries=1)
        return jsonify(text=text)
    except Exception as e:
        app.logger.error("analyze failed: %s", e)
        return jsonify(error="تعذر التحليل. راجع المفتاح واسم الموديل ورسالة الترمنال."), 502

def mentioned_hotspots(text):
    q = (text or "").strip()
    if not q:
        return []
    found = []
    seen = set()
    for city, rows in HOTSPOTS.items():
        if city in q:
            for r in rows:
                key = (city, r["name"])
                if key not in seen:
                    seen.add(key)
                    found.append((city, r))
        for r in rows:
            parts = [p.strip() for p in r["name"].split("/") if len(p.strip()) >= 3]
            if r["name"] in q or any(p in q for p in parts):
                key = (city, r["name"])
                if key not in seen:
                    seen.add(key)
                    found.append((city, r))
    return found[:5]

@app.post("/api/chat")
def chat():
    key = os.getenv("GEMINI_API_KEY")
    if not key: return jsonify(error="مفتاح Gemini مش متضاف في ملف .env على السيرفر."), 500
    try:
        body = request.get_json()
        lat, lon = coords(body)
        msgs = [{"role": "model" if m["role"] == "model" else "user",
                 "parts": [{"text": str(m["text"])[:800]}]} for m in body["messages"][-5:]]
        last_user_text = ""
        for m in reversed(body["messages"]):
            if m.get("role") != "model":
                last_user_text = str(m.get("text", ""))
                break

        near = nearest_hotspot(lat, lon)
        local_info = (
            f"بيانات محلية بدقة تقريبية 1 كم لأقرب منطقة مرصودة للـ pin ({near[2]['name']} - {near[1]}): "
            f"الحرارة المسجلة {near[2]['temp']}°م (المسافة التقريبية {near[0]:.1f} كم)."
            if near else
            "لا توجد نقطة محلية بدقة 1 كم على بُعد أقل من 3 كم من الـ pin الحالي."
        )

        extra_spots = mentioned_hotspots(last_user_text)
        if extra_spots:
            items = " | ".join(
                f"{r['name']} ({city}): {r['temp']}°م" for city, r in extra_spots
            )
            focus_info = (
                f"المستخدم يسأل عن منطقة محددة: {items} (دقة ~1 كم). "
                "ركّز إجابتك على المنطقة المذكورة في السؤال ولا تقحم بيانات الـ pin إلا إذا طلب المستخدم مقارنة أو ذكره."
            )
        else:
            near = nearest_hotspot(lat, lon)
            focus_info = (
                f"بيانات محلية بدقة تقريبية 1 كم لأقرب منطقة مرصودة للـ pin ({near[2]['name']} - {near[1]}): "
                f"الحرارة المسجلة {near[2]['temp']}°م (المسافة التقريبية {near[0]:.1f} كم)."
                if near else
                "لا توجد نقطة محلية بدقة 1 كم على بُعد أقل من 3 كم من الـ pin الحالي."
            )

        c_data = climate(lat, lon)
        compact_climate = {k: v for k, v in c_data.items() if k != "forecasts"}

        system = (
            "أنت مساعد UrbanSense AI للحرارة الحضرية والتشجير في مصر. رد بلغة المستخدم باختصار وبنص عادي. "
            "استخدم الأرقام والبيانات المرفقة بدقة ولا تخترع أرقاما أو قياسات غير موجودة فيها. "
            "وعند الأسئلة العامة عن أسباب الحرارة الحضرية أو حلول التشجير والتبريد، "
            "اشرح العوامل الحضرية المعروفة بشكل عام ومختصر مع التوضيح أن البيانات الحالية لا تفصل أثر كل مصدر على حدة.\n"
            f"{focus_info}\n"
            f"بيانات السلسلة والاتجاه للمرجع ({lat},{lon}): {json.dumps(compact_climate)}"
        )
        text = gemini_generate(key, msgs, system=system, timeout=25, retries=1)
        return jsonify(text=text)
    except Exception as e:
        app.logger.error("chat failed: %s", e)
        return jsonify(error="المساعد مش قادر يرد دلوقتي."), 502

if __name__ == "__main__":
    app.run(host=HOST, port=PORT)