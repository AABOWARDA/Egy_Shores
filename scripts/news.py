"""Fetch coastal / weather news for Egypt's Mediterranean coast from Google News RSS into data/news.json."""
import urllib.request, urllib.parse, xml.etree.ElementTree as ET, json, email.utils, datetime, os

QUERIES = [
    ("nawa",    "ar", 'نوة الإسكندرية OR نوات الإسكندرية OR "حالة البحر" الإسكندرية'),
    ("erosion", "ar", '"نحر الشواطئ" OR "حماية الشواطئ" OR "تآكل الشواطئ" OR "هيئة حماية الشواطئ"'),
    ("weather", "ar", 'الأرصاد أمطار "السواحل الشمالية" OR "ارتفاع الأمواج" المتوسط OR "إغلاق بوغاز"'),
    ("coast",   "ar", '"ارتفاع منسوب سطح البحر" مصر OR "شواطئ دمياط" OR "شواطئ رشيد" OR "ساحل العريش" OR "مرسى مطروح" أمواج'),
    ("en",      "en", 'Egypt coast erosion OR Alexandria storm OR "Nile Delta" sea level'),
]
MAX_AGE_DAYS, MAX_ITEMS = 45, 80

def fetch(q, lang):
    hl, ceid = ("ar", "EG:ar") if lang == "ar" else ("en", "EG:en")
    url = "https://news.google.com/rss/search?" + urllib.parse.urlencode({"q": q + " when:45d", "hl": hl, "gl": "EG", "ceid": ceid})
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Egy_Shores news bot)"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return ET.fromstring(r.read())

def main():
    now = datetime.datetime.now(datetime.timezone.utc)
    items, seen = [], set()
    for tag, lang, q in QUERIES:
        try:
            root = fetch(q, lang)
        except Exception as e:
            print("query failed", tag, e); continue
        for it in root.iter("item"):
            title = (it.findtext("title") or "").strip()
            link = (it.findtext("link") or "").strip()
            src = it.find("source")
            source = (src.text or "").strip() if src is not None else ""
            if source and title.endswith(" - " + source):
                title = title[: -len(" - " + source)]
            try:
                dt = email.utils.parsedate_to_datetime(it.findtext("pubDate"))
            except Exception:
                continue
            if (now - dt).days > MAX_AGE_DAYS:
                continue
            key = title[:80]
            if not title or key in seen:
                continue
            seen.add(key)
            items.append({"t": title, "u": link, "s": source, "d": dt.astimezone(datetime.timezone.utc).isoformat(), "g": tag})
    items.sort(key=lambda x: x["d"], reverse=True)
    os.makedirs("data", exist_ok=True)
    with open("data/news.json", "w", encoding="utf-8") as f:
        json.dump({"updated": now.isoformat(), "items": items[:MAX_ITEMS]}, f, ensure_ascii=False, indent=0)
    print(len(items), "items")

if __name__ == "__main__":
    main()
