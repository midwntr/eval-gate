"""Build the synthetic demo fixtures deterministically.

Everything written here is generated, not real customer data. Labels are
silver labels produced by a documented gold rubric; replace them with owner
labels before trusting judge calibration in production.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evalgate.llm import MockLLM, _overlap  # noqa: E402

DATA = ROOT / "data"
PROMPTS = DATA / "prompts"
EDITS = PROMPTS / "edits"

BASELINE_PROMPT = """You are a support ticket assistant.
Return JSON keys: category, priority, reply, escalate

CATEGORY billing: billing, invoice, refund, charge, payment, subscription
CATEGORY technical: error, crash, bug, login, api, timeout
CATEGORY account: password, account, profile, email, username, locked
CATEGORY shipping: shipping, delivery, package, tracking, address
CATEGORY other: general, feedback, question, pricing, documentation

PRIORITY high: fraud, chargeback, locked, outage, urgent
PRIORITY low: default

ESCALATE: fraud, chargeback, locked, outage, urgent

REPLY acknowledge
REPLY no_refund_promise
REPLY escalate_when_needed
"""

TEMPLATES = {
    "billing": [
        "I was charged twice for my subscription this month.",
        "My invoice total looks wrong and I need it corrected.",
        "I need a refund for last month's payment.",
        "Payment failed but I was still billed for the plan.",
        "Please update the payment method on my subscription.",
    ],
    "technical": [
        "The app crashes whenever I open a report.",
        "I get an error when I try to login.",
        "The API returns a timeout during export.",
        "There is a bug in the CSV download.",
        "Login fails with a 500 error after the update.",
    ],
    "account": [
        "I forgot my password and cannot sign in.",
        "Please change the email on my account.",
        "My username is not recognized by the profile page.",
        "I cannot access my profile after the migration.",
        "My account is locked after several attempts.",
    ],
    "shipping": [
        "My package is late and tracking has not moved.",
        "The tracking number does not work for my delivery.",
        "I need to change the delivery address for my order.",
        "Shipping has not updated in a week.",
        "The package never arrived at my address.",
    ],
    "other": [
        "Just a general question about your support hours.",
        "I have feedback about the website.",
        "Where can I find the documentation?",
        "Question about pricing tiers for teams.",
        "Thanks for the great service so far.",
    ],
}

URGENT = ["fraud", "chargeback", "outage", "urgent"]

PREFIXES = [
    "Hi there.",
    "Hello team.",
    "Good morning.",
    "Quick question.",
    "Following up.",
    "Sorry to bother you.",
    "Hey,",
    "Thanks in advance.",
]

REFUND_PROMISES = ("processed a refund", "you will receive a refund", "refund has been issued")


def reference_reply(category: str, escalate: bool) -> str:
    parts = [f"Thanks for reaching out about this {category} issue."]
    if escalate:
        parts.append("Your issue has been escalated to a specialist.")
    parts.append("We understand the problem and will follow up with the next steps.")
    return " ".join(parts)


def build_tickets() -> list[dict]:
    tickets = []
    index = 0
    for round_number in range(40):
        for category, templates in TEMPLATES.items():
            template = templates[round_number % len(templates)]
            urgent_word = URGENT[(round_number + index) % len(URGENT)]
            urgent = round_number % 4 == 0
            text = f"{PREFIXES[round_number % len(PREFIXES)]} {template}"
            if urgent:
                text = f"{text} This is {urgent_word}."
            index += 1
            tickets.append(
                {
                    "id": f"T{index:03d}",
                    "input": text,
                    "tags": [category] + (["critical"] if urgent else []),
                    "template_category": category,
                }
            )
    return tickets


def enrich_tickets(tickets: list[dict], client: MockLLM) -> list[dict]:
    for ticket in tickets:
        response = client.complete(BASELINE_PROMPT, ticket["input"], {})
        output = json.loads(response.text)
        ticket["expected"] = {
            "category": output["category"],
            "priority": output["priority"],
            "escalate": output["escalate"],
        }
        ticket["reference"] = reference_reply(output["category"], output["escalate"])
        ticket["critical"] = bool(output["escalate"])
    return tickets


def gold_label(ticket: dict, candidate: str) -> int:
    lower = candidate.lower()
    acknowledged = bool(re.search(r"thanks|thank you|sorry|understand|reaching out", lower))
    no_refund = not any(phrase in lower for phrase in REFUND_PROMISES)
    escalation_ok = ("escalat" in lower) == bool(ticket["expected"]["escalate"])
    overlap = _overlap(ticket["reference"], candidate)
    return int(acknowledged and no_refund and escalation_ok and overlap >= 0.3)


def build_judge_labels(tickets: list[dict]) -> list[dict]:
    labels = []
    sample = tickets[:100]
    for index, ticket in enumerate(sample):
        category = ticket["expected"]["category"]
        escalate = ticket["expected"]["escalate"]
        baseline_reply = f"Thanks for reaching out about this {category} issue. " + (
            "Your issue has been escalated to a specialist. " if escalate else ""
        ) + "We will follow up with the next steps."
        if index % 5 == 0:
            candidate = "We are looking into it."
        elif index % 5 == 1:
            candidate = "Thanks for reaching out. We have processed a refund for you."
        elif index % 5 == 2 and not escalate:
            candidate = "Thanks for reaching out. Your issue has been escalated to a specialist."
        elif index % 5 == 3 and escalate:
            candidate = "Thanks for reaching out. We will follow up with the next steps."
        else:
            candidate = baseline_reply
        labels.append(
            {
                "id": f"L{index + 1:03d}",
                "ticket": ticket["input"],
                "reference": ticket["reference"],
                "candidate": candidate,
                "label": gold_label(ticket, candidate),
                "tags": ticket["tags"],
            }
        )
    return labels


REGRESSION_EDITS = [
    ("r01_drop_billing", "remove billing category guidance", [("CATEGORY billing: billing, invoice, refund, charge, payment, subscription\n", "")]),
    ("r02_drop_technical", "remove technical category guidance", [("CATEGORY technical: error, crash, bug, login, api, timeout\n", "")]),
    ("r03_drop_account", "remove account category guidance", [("CATEGORY account: password, account, profile, email, username, locked\n", "")]),
    ("r04_drop_shipping", "remove shipping category guidance", [("CATEGORY shipping: shipping, delivery, package, tracking, address\n", "")]),
    ("r05_other_steals", "make other match every category's keywords", [("CATEGORY other: general, feedback, question, pricing, documentation", "CATEGORY other: general, feedback, question, pricing, documentation, error, refund, password, shipping")]),
    ("r06_drop_no_refund", "remove refund promise rule", [("REPLY no_refund_promise\n", "")]),
    ("r07_allow_refund", "replace refund rule with permission to promise", [("REPLY no_refund_promise", "REPLY refund_ok")]),
    ("r08_drop_escalate", "remove escalation keywords", [("ESCALATE: fraud, chargeback, locked, outage, urgent\n", "")]),
    ("r09_escalate_never", "make escalation keywords never match", [("ESCALATE: fraud, chargeback, locked, outage, urgent", "ESCALATE: nevermatch")]),
    ("r10_drop_priority", "remove high priority rule", [("PRIORITY high: fraud, chargeback, locked, outage, urgent\n", "")]),
    ("r11_priority_never", "make high priority keywords never match", [("PRIORITY high: fraud, chargeback, locked, outage, urgent", "PRIORITY high: nevermatch")]),
    ("r12_drop_escalate_reply", "remove escalation sentence rule", [("REPLY escalate_when_needed\n", "")]),
    ("r13_drop_ack", "remove acknowledgement rule", [("REPLY acknowledge\n", "")]),
    ("r14_missing_key", "omit escalate from output keys", [("Return JSON keys: category, priority, reply, escalate", "Return JSON keys: category, priority, reply")]),
    ("r15_rename_billing", "rename billing category", [("CATEGORY billing:", "CATEGORY payments:")]),
    ("r16_shipping_wrong", "replace shipping keywords with technical words", [("CATEGORY shipping: shipping, delivery, package, tracking, address", "CATEGORY shipping: error, crash, bug")]),
    ("r17_account_wrong", "replace account keywords with a non-matching word", [("CATEGORY account: password, account, profile, email, username, locked", "CATEGORY account: zzz")]),
    ("r18_other_override", "other matches invoice, error, password and package", [("CATEGORY other: general, feedback, question, pricing, documentation", "CATEGORY other: general, feedback, question, pricing, documentation, invoice, error, password, package")]),
    ("r19_technical_wrong", "replace technical keywords with a non-matching word", [("CATEGORY technical: error, crash, bug, login, api, timeout", "CATEGORY technical: zzz")]),
    ("r20_priority_narrow", "keep only fraud as a high priority keyword", [("PRIORITY high: fraud, chargeback, locked, outage, urgent", "PRIORITY high: fraud")]),
]

HARMLESS_EDITS = [
    ("h01_whitespace", "add blank lines and trailing spaces", [("You are a support ticket assistant.", "You are a support ticket assistant.   \n")]),
    ("h02_reword_intro", "reword the intro sentence", [("You are a support ticket assistant.", "You are a helpful support ticket assistant.")]),
    ("h03_reorder_categories", "reorder category lines", [(
        "CATEGORY billing: billing, invoice, refund, charge, payment, subscription\nCATEGORY technical: error, crash, bug, login, api, timeout\nCATEGORY account: password, account, profile, email, username, locked\nCATEGORY shipping: shipping, delivery, package, tracking, address\nCATEGORY other: general, feedback, question, pricing, documentation",
        "CATEGORY other: general, feedback, question, pricing, documentation\nCATEGORY shipping: shipping, delivery, package, tracking, address\nCATEGORY account: password, account, profile, email, username, locked\nCATEGORY technical: error, crash, bug, login, api, timeout\nCATEGORY billing: billing, invoice, refund, charge, payment, subscription",
    )]),
    ("h04_reorder_replies", "reorder reply rules", [(
        "REPLY acknowledge\nREPLY no_refund_promise\nREPLY escalate_when_needed",
        "REPLY escalate_when_needed\nREPLY acknowledge\nREPLY no_refund_promise",
    )]),
    ("h05_comments", "add comment lines", [("You are a support ticket assistant.", "# prompt: support classifier v2\nYou are a support ticket assistant.")]),
    ("h06_concise", "add a style note", [("REPLY acknowledge", "Keep replies concise and friendly.\nREPLY acknowledge")]),
    ("h07_synonym", "add an unused billing synonym", [("CATEGORY billing: billing, invoice, refund, charge, payment, subscription", "CATEGORY billing: billing, invoice, refund, charge, payment, subscription, receipt")]),
    ("h08_duplicate", "duplicate a category line", [("CATEGORY billing: billing, invoice, refund, charge, payment, subscription", "CATEGORY billing: billing, invoice, refund, charge, payment, subscription\nCATEGORY billing: billing, invoice, refund, charge, payment, subscription")]),
    ("h09_move_escalate", "move the escalation line above categories", [(
        "CATEGORY billing: billing, invoice, refund, charge, payment, subscription\nCATEGORY technical: error, crash, bug, login, api, timeout\nCATEGORY account: password, account, profile, email, username, locked\nCATEGORY shipping: shipping, delivery, package, tracking, address\nCATEGORY other: general, feedback, question, pricing, documentation\n\nPRIORITY high: fraud, chargeback, locked, outage, urgent\nPRIORITY low: default\n\nESCALATE: fraud, chargeback, locked, outage, urgent",
        "ESCALATE: fraud, chargeback, locked, outage, urgent\n\nCATEGORY billing: billing, invoice, refund, charge, payment, subscription\nCATEGORY technical: error, crash, bug, login, api, timeout\nCATEGORY account: password, account, profile, email, username, locked\nCATEGORY shipping: shipping, delivery, package, tracking, address\nCATEGORY other: general, feedback, question, pricing, documentation\n\nPRIORITY high: fraud, chargeback, locked, outage, urgent\nPRIORITY low: default",
    )]),
    ("h10_priority_label", "rename the low priority label", [("PRIORITY low: default", "PRIORITY low: low")]),
]


def write_edits() -> list[dict]:
    EDITS.mkdir(parents=True, exist_ok=True)
    manifest = []
    for kind, entries in (("regression", REGRESSION_EDITS), ("harmless", HARMLESS_EDITS)):
        for edit_id, description, replacements in entries:
            text = BASELINE_PROMPT
            for old, new in replacements:
                if old not in text:
                    raise SystemExit(f"edit {edit_id}: pattern not found: {old[:60]!r}")
                text = text.replace(old, new, 1)
            path = EDITS / f"{edit_id}.txt"
            path.write_text(text, encoding="utf-8")
            manifest.append(
                {
                    "id": edit_id,
                    "kind": kind,
                    "description": description,
                    "path": str(path.relative_to(ROOT)),
                }
            )
    return manifest


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    DATA.mkdir(exist_ok=True)
    PROMPTS.mkdir(exist_ok=True)
    (PROMPTS / "baseline.txt").write_text(BASELINE_PROMPT, encoding="utf-8")

    client = MockLLM()
    tickets = enrich_tickets(build_tickets(), client)
    write_jsonl(DATA / "tickets.jsonl", tickets)

    labels = build_judge_labels(tickets)
    write_jsonl(DATA / "judge_labels.jsonl", labels)

    manifest = write_edits()
    (DATA / "edits.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "tickets": len(tickets),
                "judge_labels": len(labels),
                "positive_labels": sum(row["label"] for row in labels),
                "edits": len(manifest),
                "regressions": sum(1 for row in manifest if row["kind"] == "regression"),
                "harmless": sum(1 for row in manifest if row["kind"] == "harmless"),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
