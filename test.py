
# from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
# STOP_WORDS = set(ENGLISH_STOP_WORDS) | {
#     "vllm", "method", "function", "class", "used", "use", "using",
#     "provide", "provides",
# }
# import re

# def tokens(text: str) -> list[str]:
#     """Keep identifiers and split snake/camel case for natural-language queries."""
#     split = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
#     print(split)
#     whole = re.findall(r"[a-zA-Z_][a-zA-Z_0-9]*", text.lower())
#     print(whole)
#     parts = re.findall(r"[a-zA-Z][a-zA-Z0-9]*", split.replace("_", " "))
#     print(parts)
#     return [w for w in whole + parts if w not in STOP_WORDS and len(w) > 1]

# print(tokens("loraAdapter Ouel-Ons vllm"))



#************************************ digest()

import hashlib
def digest(text: str) -> str:
    """Identify content without depending on modification timestamps."""
    print(text.encode())
    d = hashlib.sha256(text.encode())
    print(d)
    print(d.__dir__)
    return hashlib.sha256(text.encode()).hexdigest()

print(digest("hello world"))