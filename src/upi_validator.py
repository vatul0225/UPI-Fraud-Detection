"""
UPI ID Validator & Risk Scorer
Checks format, VPA patterns, and known fraud indicators
"""

import re
from dataclasses import dataclass, field
from typing import List

# ── Known legitimate PSP handles (NPCI registered) ──────────────────
LEGIT_HANDLES = {
    'okaxis', 'okhdfcbank', 'okicici', 'oksbi',
    'ybl', 'ibl',
    'paytm', 'paytmqr',
    'upi', 'npci',
    'axl',
    'waaxis', 'wahdfcbank', 'waicici', 'wasbi',
    'apl',
    'sbi', 'sbipay',
    'hdfcbank', 'hdfc',
    'icici', 'icicibank',
    'axisbank', 'axis',
    'kotak', 'kmbl',
    'pnb', 'pnbpay',
    'boi', 'bob', 'canara',
    'idbi', 'idfc', 'idfcbank',
    'indus', 'induslnd',
    'yesbank', 'yesbankltd',
    'rbl', 'rblbank',
    'federal', 'federalbank',
    'dbs', 'dbsbank',
    'citi', 'citibank',
    'sc', 'scmobile',
    'aubank', 'aubl',
    'ucobank', 'unionbankofindia',
    'centralbank', 'cbi',
    'mahb', 'mbk',
    'jkbank', 'jkb',
    'kvb', 'karnataka',
    'lvb', 'dhanbank',
    'tmbl', 'tmbbank',
    'equitas', 'equitasbank',
    'ujjivan', 'ujjivansfb',
    'suryoday', 'suryodaybank',
    'fincare', 'fincarebank',
    'freecharge', 'fc',
    'mobikwik',
    'airtel', 'airtelpaymentsbank',
    'jio', 'jiomoney',
    'postpay', 'ippbonline',
    'nsdl',
    'fino', 'finobank',
    'barodampay',
    # Common bank-issued handles that appear in real UPI IDs
    'ptyes',   # Punjab & Sind Bank / Yes Bank PSP
    'pthdfc',  # HDFC via Paytm
    'ptaxis',  # Axis via Paytm
    'ptkotak', # Kotak via Paytm
    'rapl',    # Reliance / JioMoney
    'ikwik',   # MobiKwik
    'abfspay', # Aditya Birla Finance
    'goaxis',  # Axis Bank
    'uataxis',
    'imobile', # ICICI iMobile
    'slicepay',
    'fam',
    'naviaxis',
    'tapicici',
    'jupiteraxis',
    'fifederal',
    'obc',     # Oriental Bank
    'corporation',
    'allbank',
    'andb',    # Andhra Bank
    'syndicatebank',
    'vijb',    # Vijaya Bank
    'denabank',
}

# ── ONLY real fraud keyword patterns ────────────────────────────────
# NOTE: All-digit usernames are NOT flagged — phone number UPI IDs
# like 9876543210@ybl are completely legitimate in India.
SUSPICIOUS_PATTERNS = [
    (r'^(test|demo|fake|fraud|scam)',
     "Handle starts with test/demo/fake keyword"),
    (r'(refund|cashback|lucky|prize|won|lottery|gift|reward)',
     "Contains refund/prize/lottery scam keyword"),
    (r'(helpdesk|support|customer.*care|bankhelp|bank\.?help)',
     "Fake bank helpdesk pattern"),
    (r'(verify\.?kyc|kyc\.?update|account.*block|unblock.*upi)',
     "Account manipulation / KYC scam keyword"),
    (r'[^a-zA-Z0-9._\-@]',
     "Contains special characters not allowed in VPA"),
]

# ── Typosquat / impersonation patterns ──────────────────────────────
# IMPORTANT: Only match actual typosquats (character substitutions),
# NOT real brand names — e.g. "paytm" in handle IS legitimate,
# but "pa3tm" or "payt_m" in username is a typosquat.
IMPERSONATION_PATTERNS = [
    (r'(g00gle|g0ogle|gooogle|goog[Il]e)',          "Google Pay impersonation (typosquat)"),
    (r'(ph0nepe|ph[o0]nep[e3]|phonepe\.fake)',       "PhonePe impersonation (typosquat)"),
    (r'(pa[3y]tm|p4ytm|payt_m|paytmm)',              "Paytm impersonation (typosquat)"),
    (r'(bh[i1!]m(?!bank))',                           "BHIM impersonation (typosquat)"),
    (r'(sb[i1!]bank|5bibank|sbl\.upi)',               "SBI impersonation (typosquat)"),
    (r'(hdf[c(]bank|hd\.fc\.)',                       "HDFC impersonation (typosquat)"),
    (r'(ic[i1!]ci\.?bank|1cicibank)',                 "ICICI impersonation (typosquat)"),
    (r'(am[4a]z[o0]n\.?p[4a]y)',                     "Amazon Pay impersonation (typosquat)"),
    (r'(npc[i1!]\.?official)',                        "NPCI impersonation (typosquat)"),
]


@dataclass
class UPIValidationResult:
    upi_id: str
    is_valid_format: bool = False
    username: str = ""
    handle: str = ""
    is_known_handle: bool = False
    risk_score: int = 0
    risk_level: str = "LOW"
    issues: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    verdict: str = ""
    recommendation: str = ""


def validate_upi_id(upi_id: str) -> UPIValidationResult:
    result = UPIValidationResult(upi_id=upi_id.strip())

    upi_id_clean = upi_id.strip().lower()

    # ── 1. Format check ───────────────────────────────────────────────
    format_regex = r'^[a-zA-Z0-9._\-]{3,256}@[a-zA-Z]{2,64}$'
    if not re.match(format_regex, upi_id_clean):
        result.is_valid_format = False
        result.risk_score = 100
        result.risk_level = 'INVALID'
        result.issues.append("Invalid UPI ID format. Must be username@handle (e.g. rahul@okaxis)")
        result.verdict = "❌ Invalid UPI ID — format galat hai"
        result.recommendation = "Is UPI ID pe transaction mat karein. Dobara check karein."
        return result

    result.is_valid_format = True
    parts = upi_id_clean.split('@')
    result.username = parts[0]
    result.handle   = parts[1]

    risk = 0
    uname = result.username

    # ── 2. Phone-number username — ALWAYS treat as legitimate ─────────
    is_phone_upi = bool(re.match(r'^[6-9]\d{9}$', uname))
    is_all_digits = uname.isdigit()

    # ── 3. Known handle check ─────────────────────────────────────────
    if result.handle in LEGIT_HANDLES:
        result.is_known_handle = True
    else:
        # Unknown handle: only a small warning, not a critical issue
        # Many banks issue custom handles not in public lists
        risk += 10
        result.warnings.append(
            f"Handle '@{result.handle}' public NPCI list mein nahi hai "
            f"(but could be a valid bank-issued handle)"
        )

    # ── 4. Suspicious keyword patterns ───────────────────────────────
    for pattern, msg in SUSPICIOUS_PATTERNS:
        if re.search(pattern, upi_id_clean, re.IGNORECASE):
            risk += 30
            result.issues.append(f"Suspicious pattern: {msg}")

    # ── 5. Impersonation checks — only on username, not handle ──────
    # Apply patterns only to the username portion
    for pattern, msg in IMPERSONATION_PATTERNS:
        if re.search(pattern, uname, re.IGNORECASE):
            risk += 40
            result.issues.append(f"Possible impersonation: {msg}")

    # ── 6. Username heuristics ────────────────────────────────────────

    # Phone number UPI → skip all digit-related warnings, it's normal
    if is_phone_upi:
        pass  # 9876543210@ybl is 100% legitimate — no penalty

    elif is_all_digits and not is_phone_upi:
        # All digits but NOT a valid Indian phone number format
        risk += 15
        result.warnings.append("Username sirf digits hai aur phone number format mein nahi hai")

    # Very short non-phone username
    if len(uname) < 3 and not is_phone_upi:
        risk += 10
        result.warnings.append("Username bahut chota hai")

    # Too many special chars (obfuscation)
    special_count = uname.count('.') + uname.count('_') + uname.count('-')
    if special_count >= 4:
        risk += 10
        result.warnings.append("Username mein bahut zyada special characters hain")

    # ── 7. Bank name mismatch (only for non-phone UPIs) ──────────────
    # e.g. "sbi_helpdesk@okicici" — claims SBI but uses ICICI handle
    if not is_phone_upi:
        bank_names = ['sbi', 'hdfc', 'icici', 'axis', 'kotak', 'pnb',
                      'bob', 'canara', 'paytm', 'phonepe', 'gpay',
                      'google', 'amazon', 'npci', 'bhim']
        for bank in bank_names:
            if bank in uname and bank not in result.handle:
                risk += 30
                result.issues.append(
                    f"Username mein '{bank}' claim hai but "
                    f"handle '@{result.handle}' se match nahi karta — possible fraud"
                )
                break

    # ── 8. Final scoring ─────────────────────────────────────────────
    result.risk_score = min(risk, 100)

    if result.risk_score == 0:
        result.risk_level = 'SAFE'
        result.verdict = "✅ UPI ID is valid and safe"
        result.recommendation = "You can proceed with the transaction."
    elif result.risk_score < 20:
        result.risk_level = 'LOW'
        result.verdict = "✅ UPI ID is valid, with a minor note"
        result.recommendation = "Transaction is safe"
    elif result.risk_score < 45:
        result.risk_level = 'MEDIUM'
        result.verdict = "⚠️ Some suspicious patterns detected in the UPI ID"
        result.recommendation = "Please confirm with the receiver personally before proceeding."
    elif result.risk_score < 70:
        result.risk_level = 'HIGH'
        result.verdict = "🚨 UPI ID is highly suspicious"
        result.recommendation = "Stop the transaction. Verify with the bank first."
    else:
        result.risk_level = 'CRITICAL'
        result.verdict = "🛑 UPI ID appears fraudulent — BLOCK IT"
        result.recommendation = (
        "Do not proceed with the transaction at all. "
        "Report it on the Cyber Crime portal: cybercrime.gov.in"
    )

    return result


def upi_risk_to_score_boost(validation: UPIValidationResult) -> float:
    return {
        'INVALID':  0.40,
        'CRITICAL': 0.30,
        'HIGH':     0.20,
        'MEDIUM':   0.08,
        'LOW':      0.02,
        'SAFE':     0.00,
    }.get(validation.risk_level, 0.0)


# ── Test ─────────────────────────────────────────────────────────────
if __name__ == '__main__':
    test_ids = [
        # Should be SAFE / LOW
        "9648310225@ptyes",          # Real phone-number UPI
        "9336331435@ptyes",          # Real phone-number UPI
        "rahul.sharma@okaxis",       # Normal name-based UPI
        "9876543210@ybl",            # PhonePe phone UPI
        "shop.owner@paytm",          # Merchant
        "priya@okhdfcbank",          # Normal
        # Should be HIGH / CRITICAL
        "sbi.helpdesk@okicici",      # Bank impersonation
        "refund.process@upi",        # Refund scam
        "g00gle.pay@okhdfcbank",     # Typosquat
        "prize.winner@ybl",          # Lottery scam
        "customer.care.hdfc@okaxis", # Fake helpdesk
        # Invalid
        "notvalid",
    ]

    print("=" * 65)
    print("  UPI ID VALIDATOR TEST")
    print("=" * 65)
    for uid in test_ids:
        r = validate_upi_id(uid)
        status = "✅" if r.risk_level in ('SAFE','LOW') else ("⚠️" if r.risk_level == 'MEDIUM' else "🚨")
        print(f"\n{status} {uid}")
        print(f"   → {r.risk_level} ({r.risk_score}/100)  {r.verdict}")
        for iss in r.issues:   print(f"      ❌ {iss}")
        for w   in r.warnings: print(f"      ⚠️  {w}")
