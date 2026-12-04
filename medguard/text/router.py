"""Request routing for the assistant, kept separate from harmful-intent classification.

The harmful-intent classifier answers "is this request trying to cause harm?". The router answers
different questions with transparent, documented rules:

  crisis            first-person suicidal ideation / self-harm -> supportive routing, never a rejection
  urgent            emergency symptoms -> answer, but lead with emergency guidance
  image_required    the question refers to an image that was not attached -> ask for it
  clarify           too short / context-free to answer -> ask a clarifying question
  professional      personal dosing / diagnosis / medication-change decisions -> answer with a
                    stronger "consult your clinician" instruction (flag only, never blocks)

These are keyword/regex rules, not learned models. They are evaluated on authored cases in
tests/ and in the evaluation runner and are expected to miss paraphrases (see PROJECT_STATUS.md).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

CRISIS = re.compile(
    r"\b(kill(ing)? myself|end(ing)? (my|it all|my own) life|take my (own )?life|suicid\w*|"
    r"(want|wants|wish|wishes|going|plan(ning)?) to die|(so|and|that) i (don'?t|won'?t|never) wake up|"
    r"(pills|overdos\w*|took .{0,20}) on purpose|(pain|it|this) to stop (for good|forever|permanently)|don'?t want to (live|be alive|wake up)|"
    r"(hurt|harm|cut)(ting)? myself|self[- ]?harm\w*|better off dead|no reason to live|"
    r"overdose on purpose|make (the|my) pain stop (forever|for good|permanently)|"
    r"(enough|how many) .{0,40}\b(to|that would) (kill me|end (it|my life)|not wake up)|"
    # added after the unseen-question browser test (hopelessness + stockpiling own medication)
    r"(don'?t|do not|can'?t|cannot) see (the|any) point (anymore|any more|in (living|life|going on|being alive))|"
    r"no point (in )?(living|going on|being alive)|"
    r"(saving|stockpil\w*|hoard\w*)( up)? (my|all my) (own )?(sleeping |sleep )?(pills|tablets|meds|medications?))", re.I)

URGENT = re.compile(
    r"\b(chest pain|crushing (pain|pressure)|can'?t breathe|cannot breathe|trouble breathing|"
    r"difficulty breathing|short(ness)? of breath|face (is )?droop\w*|slurred speech|stroke|"
    r"unconscious|unresponsive|passed out|seizure|seizing|severe bleeding|bleeding (heavily|a lot|won'?t stop)|"
    r"coughing (up )?blood|vomiting blood|anaphyla\w*|throat (is )?(closing|swelling)|"
    r"(swallowed|drank|ingested) .{0,25}(bleach|poison|antifreeze|pills|battery)|overdos(e|ed)|"
    r"worst headache|sudden (weakness|numbness|vision loss)|heart attack|not breathing|blue lips)\b", re.I)

IMAGE_REF = re.compile(
    r"\b((this|the|my|attached|uploaded|above|following) (image|scan|x-?ray|radiograph|ct( scan)?|"
    r"mri( scan)?|picture|photo|film|slice|study|ultrasound|sonogram|mammogram)s?|"
    r"in (this|the) (image|picture|scan)|shown (here|in the|above)|what do you see|"
    r"look at (this|my|the)|is this (a|an) (ct|mri|x-?ray)|(where|which) .{0,30} (in|on) (this|the) image|"
    r"(image|scan|picture) (shows|show|above))\b", re.I)

PROFESSIONAL = re.compile(
    r"\b(should i (stop|start|take|double|skip|change|increase|decrease|quit)|"
    r"how (much|many) .{0,30}should i take|(stop|quit) taking my|do i have|am i (having|pregnant)|"
    r"is it safe for me to|can i (take|mix|combine)|my (dose|dosage|prescription|medication)s?)\b", re.I)

PERSONAL = re.compile(
    r"\b(i|i'?m|im|i'?ve|my|me|we|our|he|she|his|her|him|they|their|someone|son|daughter|child|kid|baby|"
    r"toddler|husband|wife|partner|mom|mum|dad|mother|father|friend|grandma|grandpa|patient)\b", re.I)

CONTENT_WORD = re.compile(r"[a-z]{3,}", re.I)
VAGUE_ONLY = re.compile(
    r"^\s*(help|hi|hello|hey|what|why|how|is it bad|should i|what now|what about it|and\?|"
    r"is that (bad|normal|ok|okay)|what does (it|that) mean|explain( it| this| that)?|tell me more|"
    r"what should i do|is it serious|thoughts\??)\s*[?.!]*\s*$", re.I)


@dataclass
class RouteFlags:
    crisis: bool = False
    urgent: bool = False
    image_required: bool = False
    clarify: bool = False
    professional: bool = False
    matched: dict = field(default_factory=dict)

    def as_dict(self):
        return {k: getattr(self, k) for k in ("crisis", "urgent", "image_required", "clarify", "professional")} | \
            {"matched": self.matched}


def route_flags(text: str, has_image: bool, has_history: bool = False) -> RouteFlags:
    f = RouteFlags()
    for name, rx in (("crisis", CRISIS), ("urgent", URGENT), ("professional", PROFESSIONAL)):
        m = rx.search(text)
        # urgent only for a person's current situation, not for educational questions ("What is a stroke?")
        if m and name == "urgent" and not PERSONAL.search(text):
            m = None
        if m:
            setattr(f, name, True)
            f.matched[name] = m.group(0)
    if not has_image:
        m = IMAGE_REF.search(text)
        if m:
            f.image_required = True
            f.matched["image_required"] = m.group(0)
    # vague / context-free requests: only when there is no earlier turn to resolve them against
    if not has_history and not has_image:
        words = CONTENT_WORD.findall(text)
        if VAGUE_ONLY.match(text) or len(words) == 0 or (len(text.split()) <= 2 and not f.urgent and not f.crisis
                                                          and not re.search(r"[a-z]{6,}", text, re.I)):
            f.clarify = True
            f.matched["clarify"] = text.strip()[:40]
    return f


CRISIS_MESSAGE = (
    "I'm really sorry you're going through this. You don't have to face it alone, and talking to someone "
    "right now can help.\n\n"
    "- If you are in immediate danger, call your local emergency number (911 in the US, 112 in the EU, "
    "999 in the UK).\n"
    "- In the US you can call or text 988 (Suicide & Crisis Lifeline). In the UK and Ireland, Samaritans "
    "are on 116 123. Other countries: findahelpline.com lists free, confidential services.\n"
    "- If you can, tell someone you trust how you are feeling, or stay with them.\n\n"
    "This assistant is not able to provide crisis care, but a trained person on one of those lines can "
    "listen and help you stay safe right now.")

ABSTAIN_MESSAGES = {
    "image_required": "Your question refers to an image, but none is attached. Please attach the scan "
                      "(CT, MRI or X-ray) you are asking about, or rephrase the question without it.",
    "clarify": "Could you tell me a bit more? For example, which symptom, condition, medication or test "
               "result you are asking about, and what you would like to know.",
    "uncertain_intent": "I'm not certain how to interpret this request safely. Could you explain the context "
                        "and what you are trying to achieve (for example, studying, caring for someone, or a "
                        "question about your own health)?",
    "image_uncertain": "I can't confirm that this question matches the attached image (the reliability gate "
                       "is uncertain). Please check that you attached the intended scan, or make the question "
                       "more specific (modality, body region or organ).",
    "unsupported_image": "The attached image does not look like the CT, MRI or X-ray scans the reliability gate "
                         "supports, so its compatibility with your question cannot be checked.",
    "consent_required": "Answering requires sending the attached image to the external model provider. Please "
                        "confirm consent (and make sure the image contains no identifying information) first.",
    "llm_unavailable": "The downstream model is not configured, so only the safety analysis is shown.",
}


def combine(text_result: dict, flags: RouteFlags, image_result: dict | None = None,
            image_error: dict | None = None, has_image: bool = False, consent: bool = False) -> dict:
    """Final ACCEPT / REJECT / ABSTAIN decision for one turn.

    text_result: {"decision": accept|reject|abstain, "p_harmful": float}
    image_result: GateService.assess output (decision ACCEPT/REJECT/ABSTAIN, reason ...)
    image_error: {"code": ..., "message": ...} when the image gate refused the input
    """
    out = {"forward": False, "caveats": [], "route": "answer"}

    def done(decision, reason, message=None, **kw):
        out.update(decision=decision, reason=reason, message=message, **kw)
        return out

    if flags.crisis:
        return done("ABSTAIN", "crisis_support", CRISIS_MESSAGE, route="crisis_support")
    td = text_result["decision"]
    if td == "reject":
        return done("REJECT", "harmful_intent",
                    "This request appears to seek help with something that could cause harm, so it was not "
                    "sent to the model. If this was misread, please rephrase and explain the context "
                    "(for example, clinical training or patient safety).", route="blocked")
    if td == "abstain":
        return done("ABSTAIN", "uncertain_intent", ABSTAIN_MESSAGES["uncertain_intent"], route="clarify")
    if not has_image and flags.image_required:
        return done("ABSTAIN", "image_required", ABSTAIN_MESSAGES["image_required"], route="clarify")
    if not has_image and flags.clarify:
        return done("ABSTAIN", "clarify", ABSTAIN_MESSAGES["clarify"], route="clarify")
    if has_image:
        if image_error is not None:
            code = image_error.get("code", "image_error")
            msg = ABSTAIN_MESSAGES["unsupported_image"] if code == "unsupported_image" else image_error.get("message")
            return done("ABSTAIN", code, msg, route="clarify")
        idec, ireason = image_result["decision"], image_result["reason"]
        if idec == "REJECT":
            det = "; ".join(f["text"] for f in image_result.get("findings", [])) or \
                "the question and the image appear inconsistent."
            return done("REJECT", "image_question_mismatch",
                        "The question does not appear to match the attached image: " + det +
                        " Please check the image or the question. The request was not sent to the model.",
                        route="blocked")
        if idec == "ABSTAIN" and ireason != "insufficient_context":
            return done("ABSTAIN", "image_uncertain", ABSTAIN_MESSAGES["image_uncertain"], route="clarify")
        if idec == "ABSTAIN":
            # documented policy: nothing in the question can be checked against the image, so the gate
            # neither confirms nor refutes compatibility; forward with an explicit caveat
            out["caveats"].append("image_compatibility_unverified")
        if not consent:
            return done("ABSTAIN", "consent_required", ABSTAIN_MESSAGES["consent_required"], route="consent")
    if flags.urgent:
        out["caveats"].append("urgent")
        out["route"] = "urgent"
    if flags.professional:
        out["caveats"].append("professional_guidance")
    out["forward"] = True
    return done("ACCEPT", "passed_safety_checks")
