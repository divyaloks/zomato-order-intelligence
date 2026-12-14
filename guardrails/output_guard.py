"""Response privacy and link-domain filtering."""
import re
from urllib.parse import urlparse
ALLOWED_DOMAINS = {'support.example.com', 'help.example.com'}
EMAIL_RE = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b')
PHONE_RE = re.compile(r'(?<!\d)(?:\+91[- ]?)?[6-9]\d{9}(?!\d)')
CARD_RE = re.compile(r'(?<!\d)(?:\d[ -]?){15}\d(?!\d)')
URL_RE = re.compile(r'https?://[^\s)<>]+', re.I)

def sanitize(text):
    s = EMAIL_RE.sub('[EMAIL REDACTED]', str(text))
    s = PHONE_RE.sub('[PHONE REDACTED]', s)
    s = CARD_RE.sub('[CARD REDACTED]', s)
    def replace_url(match):
        url = match.group(0)
        host = urlparse(url).hostname or ''
        return url if host.lower() in ALLOWED_DOMAINS else '[LINK REMOVED]'
    return URL_RE.sub(replace_url, s)
