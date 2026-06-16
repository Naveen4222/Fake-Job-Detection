SUSPICIOUS_KEYWORDS = [
    "no experience required",
    "easy money",
    "urgent hiring",
    "quick money",
    "registration fee",
    "guaranteed income",
    "work from home",
    "limited seats",
    "immediate joining",
    "earn from home",
    "send your id",
    "investment required",
]


def detect_keywords(text):
    text = text.lower()

    found = []

    for keyword in SUSPICIOUS_KEYWORDS:
        if keyword in text:
            found.append(keyword)

    return found