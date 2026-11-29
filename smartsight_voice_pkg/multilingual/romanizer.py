"""Devanagari to Phonetic Latin Romanizer for natural TTS playback."""
from __future__ import annotations

import re

# Direct phrase mapping for frequent SmartSight responses (for optimal natural rhythm)
PHRASE_TRANSLITERATIONS = {
    # Marathi acks & system phrases
    "हो?": "Ho?",
    "हो": "Ho",
    "नाही": "Naahi",
    "स्मार्ट साईट सज्ज आहे.": "Smart Sight sajja aahe.",
    "मला सध्या आजूबाजूची माहिती उपलब्ध नाही.": "Mala sadhya aajubajuchi maahiti uplabdh naahi.",
    "भाषा बदलून मराठी करण्यात आली आहे.": "Bhasha badalun Marathi karnyat aali aahe.",
    "ऑटोमॅटिक भाषा मोड सुरू करण्यात आला आहे.": "Automatic bhasha mode suru karnyat aala aahe.",
    "मी अजून काहीही बोललो नाही.": "Mee ajun kahihi bolalo naahi.",
    "शेवटच्या स्कॅननुसार, ": "Shevatcya scan nusaar, ",
    "डाव्या बाजूला कोणतीही वस्तू दिसत नाही.": "Davya bajula kontihi vastu disat naahi.",
    "उजव्या बाजूला कोणतीही वस्तू दिसत नाही.": "Ujavya bajula kontihi vastu disat naahi.",
    "समोर कोणतीही वस्तू दिसत नाही.": "Samor kontihi vastu disat naahi.",
    "आजूबाजूचा परिसर: ": "Aajubajucha parisar: ",

    # Hindi acks & system phrases
    "हाँ?": "Haan?",
    "हाँ": "Haan",
    "नहीं": "Nahi",
    "स्मार्ट साइट तैयार है।": "Smart Sight taiyaar hai.",
    "मुझे अभी आसपास की जानकारी उपलब्ध नहीं है।": "Mujhe abhi aaspaas ki jaankaari uplabdh nahi hai.",
    "भाषा बदलकर हिंदी कर दी गई है।": "Bhasha badalkar Hindi kar di gayi hai.",
    "ऑटोमैटिक भाषा मोड चालू कर दिया गया है।": "Automatic bhasha mode chaalu kar diya gaya hai.",
    "मैंने अभी कुछ नहीं कहा है।": "Maine abhi kuch nahi kaha hai.",
    "पिछली जानकारी के अनुसार, ": "Pichhli jaankaari ke anusaar, ",
    "बाईं ओर कोई वस्तु नहीं दिख रही है।": "Bayein ore koi vastu nahi dikh rahi hai.",
    "दाईं ओर कोई वस्तु नहीं दिख रही है।": "Daayein ore koi vastu nahi dikh rahi hai.",
    "सामने कोई वस्तु नहीं दिख रही है।": "Saamne koi vastu nahi dikh rahi hai.",
    "आसपास की स्थिति: ": "Aaspaas ki sthiti: ",
}

# Devanagari character tables
VOWELS = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo",
    "ऋ": "ru", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au",
    "अं": "an", "अः": "aha", "ॲ": "a", "ऑ": "o",
}

MATRAS = {
    "ा": "aa", "ि": "i", "ी": "ee", "ु": "u", "ू": "oo",
    "ृ": "ru", "े": "e", "ै": "ai", "ो": "o", "ौ": "au",
    "ं": "n", "ः": "h", "ॅ": "a", "ॉ": "o", "्": "",
}

CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ng",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "ny",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh",
    "ष": "sh", "स": "s", "ह": "h", "ळ": "l", "क्ष": "ksh", "ज्ञ": "dny",
}

def to_phonetic_roman(text: str) -> str:
    """Convert Devanagari Hindi/Marathi sentence to clean phonetic English for TTS."""
    # Check exact phrase cache first
    trimmed = text.strip()
    if trimmed in PHRASE_TRANSLITERATIONS:
        return PHRASE_TRANSLITERATIONS[trimmed]

    # Partial phrase replacements
    out = trimmed
    for dev, rom in PHRASE_TRANSLITERATIONS.items():
        if dev in out:
            out = out.replace(dev, rom)

    # Word-level replacement for standard vocabulary
    word_map = {
        "थांबा!": "Thamba!",
        "थांबा": "Thamba",
        "सावधान!": "Saavdhaan!",
        "सावधान": "Saavdhaan",
        "रुकिए!": "Rukiye!",
        "रुकिए": "Rukiye",
        "तुमच्या": "Tumchya",
        "तुमच्यासमोर": "Tumchya samor",
        "समोर": "samor",
        "डाव्या": "davya",
        "उजव्या": "ujavya",
        "बाजूला": "bajula",
        "आहे.": "aahe.",
        "आहे": "aahe",
        "आहेत.": "aahet.",
        "आहेत": "aahet",
        "कृपया": "Krupya",
        "सावधगिरीने": "savadhgirine",
        "पुढे": "pudhe",
        "जा.": "ja.",
        "जा": "ja",
        "अडथळा": "adthala",
        "म्हणून": "mhanun",
        "खड्डा": "khadda",
        "पायऱ्या": "payrya",
        "खाली": "khali",
        "उतरणाऱ्या": "utarnarya",
        "वर": "var",
        "जाणाऱ्या": "janarya",
        "येत": "yet",
        "टेबल": "table",
        "खुर्ची": "chair",
        "भिंत": "wall",
        "व्यक्ती": "vyakti",
        "माणूस": "manus",
        "गाडी": "gaadi",
        "कार": "car",
        "बस": "bus",
        "ट्रक": "truck",
        "कचऱ्याचा डबा": "dustbin",
        "झाड": "tree",
        "प्राणी": "animal",
        "वस्तू": "vastu",
        "रस्ता दुभाजक": "divider",
        "दिवा": "streetlight",
        "पादचारी रस्ता": "footpath",
        "झेंब्रा क्रॉसिंग": "zebra crossing",
        "बस थांबा": "bus stop",
        "अंतर ठेवून": "antar thevun",
        "सुरक्षित": "surakshit",
        "मार्ग": "maarg",
        "उपलब्ध": "uplabdh",
        # Hindi common words
        "आपके": "Aapke",
        "सामने": "saamne",
        "बाईं": "bayi",
        "दाईं": "daayi",
        "ओर": "ore",
        "तरफ": "taraf",
        "है.": "hai.",
        "है": "hai",
        "हैं.": "hain.",
        "हैं": "hain",
        "सावधानी": "saavdhaani",
        "से": "se",
        "आगे": "aage",
        "बढ़ें.": "badhein.",
        "बढ़ें": "badhein",
        "संभलकर": "sambhal kar",
        "कदम": "kadam",
        "रखें": "rakhein",
        "रुकावट": "rukavat",
        "के": "ke",
        "रूप": "roop",
        "में": "mein",
        "गड्ढा": "gaddha",
        "सीढ़ियाँ": "seedhiyan",
        "नीचे": "neeche",
        "उतरने": "utarne",
        "वाली": "wali",
        "ऊपर": "upar",
        "जाने": "jaane",
        "मौजूद": "maujood",
        "आ": "aa",
        "रहा": "raha",
        "रही": "rahi",
        "बचकर": "bachkar",
        "मेज": "table",
        "कुर्सी": "chair",
        "दीवार": "deevaar",
    }

    words = out.replace("।", ".").split()
    new_words = []
    for w in words:
        clean = w.strip(".,!?\"'")
        punct = w[len(clean):] if len(clean) < len(w) else ""
        lead = w[:len(w) - len(clean) - len(punct)]
        if clean in word_map:
            new_words.append(lead + word_map[clean] + punct)
        elif w in word_map:
            new_words.append(word_map[w])
        else:
            # Fallback character-by-character phonetic rule
            has_dev = any("\u0900" <= c <= "\u097f" for c in w)
            if has_dev:
                res = []
                chars = list(w)
                i = 0
                while i < len(chars):
                    c = chars[i]
                    if c in VOWELS:
                        res.append(VOWELS[c])
                    elif c in CONSONANTS:
                        base = CONSONANTS[c]
                        # check next character for matra or halant
                        if i + 1 < len(chars):
                            next_c = chars[i + 1]
                            if next_c in MATRAS:
                                res.append(base + MATRAS[next_c])
                                i += 1
                            else:
                                res.append(base + "a")
                        else:
                            res.append(base)
                    elif c in MATRAS:
                        res.append(MATRAS[c])
                    else:
                        res.append(c)
                    i += 1
                new_words.append("".join(res))
            else:
                new_words.append(w)

    result = " ".join(new_words)
    # Clean up duplicate spaces
    return re.sub(r"\s+", " ", result).strip()
