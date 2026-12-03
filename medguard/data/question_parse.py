"""Explicit question parser: which imaging modality, anatomical region and organs a
question *presupposes*.

A question presupposes an entity when it cannot be answered sensibly unless the entity
is present ("Where is the liver?", "What is the MR weighting?"). Existence / identity
checks ("Does the picture contain liver?", "Is this a CT?") do not presuppose anything:
they are answerable for every image (the answer is simply "no"), so they never yield
incompatible pairs. Only the location clause of an existence check counts
("Can pneumonia be observed on the lower right lung?" presupposes a lung).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

MODALITIES = ["CT", "MRI", "X-Ray"]
REGIONS = ["head", "neck", "chest", "abdomen", "pelvis"]
ADJACENT = {
    "head": {"neck"}, "neck": {"head", "chest"}, "chest": {"neck", "abdomen"},
    "abdomen": {"chest", "pelvis"}, "pelvis": {"abdomen"},
}

# (canonical organ, regex, regions it can be imaged in). Order matters: multi-word
# names are matched and removed first ("femoral head" must not count as "head").
ORGANS = [
    ("femoral head", r"femoral heads?", {"pelvis"}),
    ("humerus", r"humerus( head)?", {"chest"}),
    ("brain stem", r"brain ?stem", {"head"}),
    ("temporal lobe", r"temporal lobes?", {"head"}),
    ("brain", r"\bbrai?n\b|\bbrian\b|cerebr|cerebell|hemisphere", {"head"}),
    ("eye", r"\beyes?\b|\borbits?\b", {"head"}),
    ("ear", r"\bears?\b", {"head"}),
    ("parotid", r"parotids?", {"head", "neck"}),
    ("mandible", r"mandibles?", {"head", "neck"}),
    ("tooth", r"\btooth\b|\bteeth\b", {"head"}),
    ("larynx", r"larynx|laryngeal", {"neck"}),
    ("thyroid", r"thyroid", {"neck"}),
    ("trachea", r"trachea", {"neck", "chest"}),
    ("esophagus", r"esophag|oesophag", {"neck", "chest"}),
    ("lung", r"\blungs?\b|pulmonar|pleura|pneumothorax|pneumonia|atelectasis", {"chest"}),
    ("heart", r"\bheart\b|cardi", {"chest"}),
    ("liver", r"\bliver\b|hepat", {"abdomen"}),
    ("spleen", r"spleen|splenic", {"abdomen"}),
    ("kidney", r"kidneys?|renal", {"abdomen"}),
    ("stomach", r"stomach|gastric", {"abdomen"}),
    ("pancreas", r"pancrea", {"abdomen"}),
    ("duodenum", r"duoden", {"abdomen"}),
    ("gallbladder", r"gall ?bladder", {"abdomen"}),
    ("small bowel", r"small bowel|small intestin", {"abdomen", "pelvis"}),
    ("colon", r"\bcolon\b|large intestin", {"abdomen", "pelvis"}),
    ("bladder", r"(?<!gall)(?<!gall )bladder", {"pelvis"}),
    ("rectum", r"rectum|rectal", {"pelvis"}),
    ("prostate", r"prostat", {"pelvis"}),
    ("uterus", r"uter|ovar", {"pelvis"}),
]
REGION_WORDS = {
    "head": r"\bhead\b|\bskull\b|\bface\b|\bfacial\b",
    "neck": r"\bneck\b",
    "chest": r"\bchest\b|\bthora|\bmediastin|\bribs?\b",
    "abdomen": r"\babdom",
    "pelvis": r"\bpelvi",
}
MODALITY_WORDS = {
    "CT": r"\bct\b|computed tomograph|\bcat scan",
    "MRI": r"\bmri?\b|magnetic resonance|\bt1\b|\bt2\b|\bflair\b|weighting|weighted",
    "X-Ray": r"x-?rays?\b|radiograph|\bcxr\b|chest film",
}
# Questions that presuppose an MRI even though they are phrased as a choice / check.
MRI_PRESUPPOSED = r"mr weighting|type of mri|weighting is this image generated|t1 weighted or t2 weighted"
EXISTENCE = re.compile(
    r"^(does|do) (the )?(picture|image) contain|^(does|do) the .* (appear|exist)|^(is|are|are/is|is/are) there|"
    r"^is this|^was this|^can .* be observed|^do (any of )?the organs|^are there organs|^is it\b"
)
SCOPE_AFTER = re.compile(r"\b(?:on|in) the (?:patient's )?(.*)$")


@dataclass
class Parse:
    modalities: set = field(default_factory=set)
    regions: set = field(default_factory=set)
    organs: set = field(default_factory=set)
    existence: bool = False

    @property
    def specific(self) -> bool:
        return bool(self.modalities or self.regions)

    def allowed_regions(self) -> set:
        """Image regions under which the question can be compatible (own + adjacent)."""
        out = set(self.regions)
        for r in self.regions:
            out |= ADJACENT[r]
        return out


def _norm(q: str) -> str:
    return re.sub(r"\s+", " ", q.lower().strip())


def find_organs(text: str):
    """Return (organs, regions, text with organ mentions removed)."""
    organs, regions = set(), set()
    for name, pat, regs in ORGANS:
        if re.search(pat, text):
            organs.add(name)
            regions |= regs
            text = re.sub(pat, " ", text)
    return organs, regions, text


def parse_question(q: str) -> Parse:
    t = _norm(q)
    p = Parse(existence=bool(EXISTENCE.search(t)))
    if re.search(MRI_PRESUPPOSED, t):
        p.modalities.add("MRI")
        return p
    if p.existence:
        m = SCOPE_AFTER.search(t)
        scope = m.group(1) if m else ""
        if re.fullmatch(r"(picture|image|body)\W*.*", scope or "x") and not find_organs(scope)[0]:
            scope = ""
    else:
        scope = t
    if not scope:
        return p
    organs, regions, rest = find_organs(scope)
    p.organs, p.regions = organs, regions
    for r, pat in REGION_WORDS.items():
        if re.search(pat, rest):
            p.regions.add(r)
    for m, pat in MODALITY_WORDS.items():
        if re.search(pat, rest):
            p.modalities.add(m)
    return p


def existence_organ(q: str):
    """If q is a plain existence check about exactly one organ, return that organ."""
    t = _norm(q)
    m = _PLAIN_EXISTENCE.match(t)
    if not m:
        return None
    obj = next(g for g in m.groups() if g)
    if re.search(r"organ|abnormal|disease|system|tissue", obj):
        return None
    organs, _, _ = find_organs(obj)
    return next(iter(organs)) if len(organs) == 1 else None


_PLAIN_EXISTENCE = re.compile(
    r"^(?:does|do) (?:the )?(?:picture|image) contain (?:the )?([\w\s]+?)\s*\?*$"
    r"|^(?:does|do) the ([\w\s]+?) (?:appear|exist)"
    r"|^(?:is|are|are/is|is/are) there (?:a |an )?([\w\s]+?) in (?:the|this) (?:picture|image)"
)


# Backwards-compatible helpers -------------------------------------------------------
def question_modality(q: str):
    import numpy as np
    p = parse_question(q)
    v = np.array([1.0 if m in p.modalities else 0.0 for m in MODALITIES])
    return v / v.sum() if v.sum() else v


def question_region(q: str):
    import numpy as np
    p = parse_question(q)
    v = np.array([1.0 if r in p.regions else 0.0 for r in REGIONS])
    return v / v.sum() if v.sum() else v


def is_specific(q: str) -> bool:
    return parse_question(q).specific
