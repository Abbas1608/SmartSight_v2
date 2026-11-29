"""Deterministic multilingual intent recognition for English, Hindi, and Marathi."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple


@dataclass
class IntentMatch:
    intent: str
    detected_language: str
    confidence: float
    params: Dict[str, Any]


class IntentRouter:
    # -------------------------------------------------------------------------
    # Intent Regex Patterns (English, Hindi Devanagari, Marathi Devanagari, Transliterated)
    # Order matters: specific entity checks precede generic direction checks!
    # -------------------------------------------------------------------------
    PATTERNS = [
        # 1. Language Switching
        (
            "switch_language",
            re.compile(
                r"(switch to|speak in|talk in|change language to)\s+(hindi|marathi|english)|"
                r"(हिंदी में बात करो|हिंदी में बोलो|हिंदी में|हिंदी भाषा|हिंदी करो|hindi me bolo|hindi me baat karo)|"
                r"(मराठी में बात करो|मराठी में बोलो|मराठी में|मराठी भाषा|मराठी करो|marathi me bolo)|"
                r"(मराठीमध्ये बोल|मराठीत बोल|मराठी भाषा|मराठी कर|marathi madhe bol|marathi madhe bola)|"
                r"(हिंदीमध्ये बोल|हिंदीत बोल|हिंदी भाषा निवडा)|"
                r"(अंग्रेजी में बात करो|अंग्रेजी में बोलो|इंग्रजीमध्ये बोल|english me bolo|speak english)",
                re.IGNORECASE,
            ),
        ),
        # 2. Auto Language Mode
        (
            "set_auto_language",
            re.compile(
                r"\b(automatic language|auto language|return to auto|auto mode)\b|"
                r"(ऑटोमैटिक भाषा मोड|ऑटो मोड|ऑटोमॅटिक भाषा)|"
                r"\b(automatic bhasha|auto bhasha)\b",
                re.IGNORECASE,
            ),
        ),
        # 3. Repeat Last Announcement
        (
            "repeat_last_announcement",
            re.compile(
                r"\b(repeat|say again|what did you say|say that again|come again)\b|"
                r"(फिर से बोलो|दोबारा बताओ|क्या कहा|फिर से कहो)|"
                r"(पुन्हा सांगा|परत बोल|काय म्हणालास)|"
                r"\b(phir se bolo|dobara batao|punha sanga|parat bol)\b",
                re.IGNORECASE,
            ),
        ),
        # 4. Check Stairs (Specific entity)
        (
            "check_stairs",
            re.compile(
                r"\b(stairs|steps|staircase|are there (any )?stairs|any steps)\b|"
                r"(सीढ़ियाँ|सीढ़ी|क्या आगे सीढ़ी है|सीढ़ियां हैं क्या)|"
                r"(पायऱ्या|पायरी|पुढे पायऱ्या आहेत का|पायऱ्या आहेत)|"
                r"\b(seedhi|seedhiyan|payrya|payri)\b",
                re.IGNORECASE,
            ),
        ),
        # 5. Check Potholes (Specific entity)
        (
            "check_potholes",
            re.compile(
                r"\b(pothole|potholes|hole|holes|any pothole)\b|"
                r"(गड्ढा|गड्ढे|आगे गड्ढा है|गड्ढा है क्या|क्या आगे गड्ढा)|"
                r"(खड्डा|खड्डे|पुढे खड्डा आहे का|खड्डा आहे)|"
                r"\b(gaddha|gaddhe|khadda|khadde)\b",
                re.IGNORECASE,
            ),
        ),
        # 6. Check Vehicles (Specific entity)
        (
            "check_vehicles",
            re.compile(
                r"\b(vehicle|vehicles|car|cars|bus|buses|truck|trucks|two wheeler|traffic)\b|"
                r"(गाड़ी|कार|बस|ट्रक|वाहन|कोई गाड़ी है)|"
                r"(वाहन|वाहने|गाडी|काही वाहने आहेत का)|"
                r"\b(gaadi|vahan|duchaki|vahane)\b",
                re.IGNORECASE,
            ),
        ),
        # 7. Check People (Specific entity)
        (
            "check_people",
            re.compile(
                r"\b(person|people|someone|anyone|human|is there (a )?person|is someone)\b|"
                r"(व्यक्ति|लोग|कोई इंसान|कोई व्यक्ति|व्यक्ति है)|"
                r"(व्यक्ती|माणूस|माणसे|कोणी व्यक्ती|व्यक्ती आहे का)|"
                r"\b(vyakti|log|insan|manus|manse)\b",
                re.IGNORECASE,
            ),
        ),
        # 8. Check General Obstacles
        (
            "check_obstacles",
            re.compile(
                r"\b(obstacle|obstacles|barrier|blockage|anything in (my )?way|anything blocking)\b|"
                r"(रुकावट|अड़चन|बाधा|कोई रुकावट है क्या)|"
                r"(अडथळा|अडथळे|काही अडथळा आहे का)|"
                r"\b(rukavat|adchan|adthala|adthale)\b",
                re.IGNORECASE,
            ),
        ),
        # 9. Describe Ahead (In front of me)
        (
            "describe_ahead",
            re.compile(
                r"\b(what('s| is)?\s*(in front of( me)?|in front|ahead|front))\b|"
                r"\b(in front of me|in front of|in front|ahead|front)\b|"
                r"(मेरे सामने क्या है|आगे क्या है|सामने क्या है|सामने क्या|सामने|आगे)|"
                r"(व्हाट इस इन फ्रंट|व्हाट इस इन फ्रंट ऑफ़|इन फ्रंट ऑफ़|फ्रंट ऑफ़|फ्रंट)|"
                r"(माझ्या\s*समोर\s*काय|समोर\s*काय|पुढे\s*काय|माझ्यासमोर|"
                r"माझ्या पुढे काय|समोर काय आहे|पुढे काय आहे|माझ्या समोर काय आहे)|"
                r"\b(samne kya hai|aage kya hai|samor kay ahe|pudhe kay ahe|samne|aage|front)\b",
                re.IGNORECASE,
            ),
        ),
        # 10. Check Left (Directional)
        (
            "check_left",
            re.compile(
                r"\b(what('s| is)? on (my )?left|check left|on (my )?left)\b|"
                r"(बाईं ओर क्या है|बाएं क्या है|बाईं तरफ क्या है|बाईं ओर)|"
                r"(डाव्या बाजूला काय आहे|डावीकडे काय आहे|डाव्या बाजूला)|"
                r"\b(baye kya hai|baye taraf kya hai|davya bajula kay ahe)\b",
                re.IGNORECASE,
            ),
        ),
        # 11. Check Right (Directional)
        (
            "check_right",
            re.compile(
                r"\b(what('s| is)? on (my )?right|check right|on (my )?right)\b|"
                r"(दाईं ओर क्या है|दाएं क्या है|दाईं तरफ क्या है|दाईं ओर)|"
                r"(उजव्या बाजूला काय आहे|उजवीकडे काय आहे|उजव्या बाजूला)|"
                r"\b(daye kya hai|daye taraf kya hai|ujavya bajula kay ahe)\b",
                re.IGNORECASE,
            ),
        ),
        # 12. Describe Scene / Surroundings
        (
            "describe_scene",
            re.compile(
                r"\b(describe|surroundings|around me|what do you see|what objects are detected)\b|"
                r"(आसपास क्या है|माहौल बताओ|चारों ओर क्या है|सब बताओ)|"
                # Marathi - flexible: आजूबाजूला, परिसर, सगळं, आजूबाजू alone
                r"(आजूबाजूला\s*काय|परिसर\s*सांगा|सगळं\s*सांग|आजूबाजू|"
                r"आजूबाजूला काय आहे|परिसर सांगा|सगळं सांग|भोवताली काय)|"
                r"\b(aaspaas kya hai|aajubajula kay ahe|parisar sanga|aajubaju)\b",
                re.IGNORECASE,
            ),
        ),
    ]

    @staticmethod
    def identify_language(text: str) -> str:
        """Heuristic language identification for English, Hindi, and Marathi."""
        # Check for phonetically transliterated English written in Devanagari
        # e.g., "व्हाट इज इन फ्रंट ऑफ मी", "प्ले स्मार्ट साइट", "फ्रंट"
        if re.search(r"(व्हाट|फ्रंट|इन\s*फ्रंट|ऑफ\s*मी|प्ले\s*स्मार्ट|व्हाट\s*डू\s*यू\s*सी|इज\s*देयर|चेक)", text):
            return "en"

        # Devanagari Unicode range: 0900-097F
        devanagari_chars = len(re.findall(r"[\u0900-\u097F]", text))
        if devanagari_chars == 0:
            if re.search(r"\b(ahe|aahe|kay|sang|sanga|madhe|bol|bola|samor|khadda|payrya)\b", text, re.I):
                return "mr"
            if re.search(r"\b(kya|hai|bolo|karo|batao|aage|samne|gaddha|seedhi|kuch)\b", text, re.I):
                return "hi"
            return "en"

        marathi_markers = re.findall(r"(आहे|काय|सांगा|सांग|मध्ये|बोल|समोर|पायऱ्या|खड्डा|आहात|नाही|आहेत|माझ्या)", text)
        hindi_markers = re.findall(r"(है|क्या|बताओ|कहो|में|करो|आगे|सामने|सीढ़ियाँ|गड्ढा|हो|नहीं|हैं|मेरे)", text)

        if len(marathi_markers) > len(hindi_markers):
            return "mr"
        return "hi"

    def route(self, user_query: str) -> IntentMatch:
        """Route user query string to an intent and language."""
        q = user_query.strip()
        lang = self.identify_language(q)
        params: Dict[str, Any] = {}

        for intent_name, pattern in self.PATTERNS:
            m = pattern.search(q)
            if m:
                if intent_name == "switch_language":
                    matched_str = m.group(0).lower()
                    if "hindi" in matched_str or "हिंदी" in matched_str:
                        params["target_language"] = "hi"
                    elif "marathi" in matched_str or "मराठी" in matched_str:
                        params["target_language"] = "mr"
                    else:
                        params["target_language"] = "en"

                return IntentMatch(
                    intent=intent_name,
                    detected_language=lang,
                    confidence=0.95,
                    params=params,
                )

        return IntentMatch(
            intent="unknown_intent",
            detected_language=lang,
            confidence=0.30,
            params={},
        )
