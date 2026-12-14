"""Proposed keep/drop list for the past-tense false friends, mirroring the paper's vowel-change criteria:
drop words shorter than three letters, function words and pronouns, contractions, names and fragments,
pairs where either word is itself a past or inflected form, and morphologically related pairs."""
SHORT_OR_FRAGMENT = {"a", "ah", "b", "c", "co", "d", "des", "der", "re", "ol", "pa", "ha", "eh", "k", "la", "go",
                     "me", "an", "he", "we", "to", "ye", "ll", "on", "san", "thro"}
FUNCTION = {"an", "are", "for", "her", "she", "she'll", "their", "they", "we", "we're", "we'll", "i'm", "to",
            "shall", "less", "off", "on", "why", "tore", "she'd", "he'd", "we'd", "they'd", "there'd", "didn't",
            "wouldn't", "lest", "oft", "amid", "toward"}
NAMES = {"juan", "lynne", "lynde", "richard", "robert", "ardan", "drouet", "seyffert", "kate", "hurst", "ferris",
         "hearse"}
PAST_OR_INFLECTED = {"swore", "flew", "drew", "tore", "gone", "lay", "haired", "shewed", "quitted", "fairest",
                     "worst", "worse", "richer", "safer", "humorist", "humorous"}
RELATED = {("complain", "complaint"), ("restrain", "restraint"), ("pursue", "pursuit"), ("shall", "shalt"),
           ("fly", "flight"), ("join", "joint"), ("hair", "haired"), ("shew", "shewed"), ("quit", "quitted")}

def judge(base, ff):
    if (base, ff) in RELATED:
        return False, "morphologically related"
    for w in (base, ff):
        if w in PAST_OR_INFLECTED:
            return False, f"'{w}' is itself an inflected form"
        if w in NAMES:
            return False, f"'{w}' is a name"
        if w in FUNCTION or "'" in w:
            return False, f"'{w}' is a function word or contraction"
        if w in SHORT_OR_FRAGMENT or len(w) < 3:
            return False, f"'{w}' is under three letters or a fragment"
    return True, ""
