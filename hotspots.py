import io, math, re
from functools import lru_cache
from xml.etree import ElementTree
import requests
from PIL import Image

BASE = "https://gibs.earthdata.nasa.gov"
DATES = [f"2026-{d}" for d in ("06-05", "06-20", "07-05", "07-20", "08-05", "08-20")]
_ = lambda s: [(n, float(a), float(b)) for n, a, b in (x.split(",") for x in s.split(";"))]
DISTRICTS = {
 "القاهرة": _("شبرا,30.098,31.244;إمبابة,30.076,31.208;وسط البلد,30.048,31.242;الزمالك,30.061,31.220;مدينة نصر,30.056,31.346;مصر الجديدة,30.091,31.322;المطرية,30.122,31.314;التجمع الخامس,30.008,31.430;المعادي,29.960,31.258;حلوان,29.842,31.334"),
 "الإسكندرية": _("المنتزه,31.283,30.015;سيدي جابر,31.219,29.942;سموحة,31.214,29.955;محرم بك,31.190,29.915;الجمرك,31.205,29.878;المكس,31.155,29.842;العجمي,31.098,29.760;العامرية,31.018,29.805"),
 "المنصورة": _("وسط المدينة,31.042,31.380;توريل,31.046,31.397;حي الجامعة,31.040,31.355;طلخا,31.054,31.378;سندوب,31.020,31.398"),
 "أسيوط": _("وسط المدينة,27.181,31.186;الوليدية,27.195,31.175;الأربعين,27.173,31.178;أسيوط الجديدة,27.270,31.290"),
 "الأقصر": _("وسط المدينة,25.696,32.642;الكرنك,25.719,32.657;العوامية,25.680,32.630;البر الغربي,25.720,32.610;طيبة الجديدة,25.750,32.720"),
 "أسوان": _("وسط المدينة,24.089,32.899;العقاد,24.075,32.905;الصداقة,24.060,32.910;غرب سهيل,24.063,32.868;أسوان الجديدة,24.180,32.860")}

@lru_cache(maxsize=1)
def colormap():
    r = requests.get(f"{BASE}/colormaps/v1.3/MODIS_Land_Surface_Temp.xml", timeout=30)
    r.raise_for_status()
    out = []
    for e in ElementTree.fromstring(r.content).iter("ColorMapEntry"):
        nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", e.get("value", ""))]
        if nums and e.get("transparent") != "true" and 150 < nums[0] < 400:
            out.append((tuple(map(int, e.get("rgb").split(","))), sum(nums)/len(nums) - 273.15))
    return out

@lru_cache(maxsize=256)
def tile(date, x, y):
    r = requests.get(f"{BASE}/wmts/epsg3857/best/MODIS_Terra_Land_Surface_Temp_Day/default/{date}/GoogleMapsCompatible_Level7/7/{y}/{x}.png", timeout=30)
    r.raise_for_status()
    return Image.open(io.BytesIO(r.content)).convert("RGBA")

def sample(date, lat, lon):
    px = (lon+180)/360 * 128 * 256
    py = (1 - math.asinh(math.tan(math.radians(lat)))/math.pi)/2 * 128 * 256
    r, g, b, a = tile(date, int(px//256), int(py//256)).getpixel((int(px % 256), int(py % 256)))
    if a == 0: return None
    dist, temp = min((sum((u-v)**2 for u, v in zip(c, (r, g, b))), t) for c, t in colormap())
    return temp if dist < 30 else None

@lru_cache(maxsize=8)
def ranking(city):
    days = []
    for d in DATES:
        vals = {n: sample(d, a, b) for n, a, b in DISTRICTS[city]}
        vals = {n: v for n, v in vals.items() if v is not None}
        if len(vals) >= 0.8*len(DISTRICTS[city]): days.append(vals)
    if not days: raise ValueError("no clear images")
    overall = sum(sum(d.values())/len(d) for d in days)/len(days)
    rows = []
    for n, a, b in DISTRICTS[city]:
        diff = [d[n] - sum(d.values())/len(d) for d in days if n in d]
        if diff: rows.append({"name": n, "lat": a, "lon": b, "temp": round(overall + sum(diff)/len(diff), 1)})
    return sorted(rows, key=lambda r: -r["temp"])
