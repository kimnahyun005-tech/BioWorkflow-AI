
import re
import unicodedata

TOKEN_PATTERN = re.compile(
    r"[가-힣]+|[a-z0-9]+(?:[-_./][a-z0-9]+)*",
    flags=re.IGNORECASE
)

def tokenize(text):
    text = unicodedata.normalize("NFKC", str(text))
    text = text.lower()
    return TOKEN_PATTERN.findall(text)
