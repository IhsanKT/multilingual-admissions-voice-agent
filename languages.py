"""The languages this assistant can hold a conversation in.

One record per language, carrying everything the pipeline needs:

    sarvam    Sarvam TTS `target_language_code`
    whisper   ISO-639-1 code for Groq Whisper
    greetings words that short-circuit to the pre-rendered `intro` clip
    questions example prompts shown as chips in the UI
    phrases   templates for the seven pre-rendered reflex clips

Adding a twelfth language means adding one record here -- no other file needs
to change.

Two code mismatches, both verified against the live APIs:
  * Odia is `od-IN` to Sarvam but `or` to Whisper. `or-IN` is rejected.
  * Sarvam's `en-IN` maps to Whisper's plain `en`.

Voices are NOT per-language on bulbul:v3 -- one speaker was confirmed working
across all eleven codes, and `target_language_code` only drives Sarvam's
pre-TTS text normalisation. Hence a single DEFAULT_SPEAKER.
"""
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, Tuple

DEFAULT_SPEAKER = "ritu"

# Asset clip names. Anything starting with "wait" is eligible as a filler while
# the brain works -- see CallPipeline.execute_turn.
CLIP_NAMES = ("welcome", "intro", "error", "fallback", "wait1", "wait2", "wait3")


@dataclass(frozen=True)
class Language:
    code: str          # our internal key, also the assets/<code>/ directory
    name: str          # English name, used in prompts
    native: str        # native-script name, shown in the picker
    sarvam: str        # Sarvam target_language_code
    whisper: str       # Groq Whisper language code
    greetings: FrozenSet[str] = field(default_factory=frozenset)
    questions: Tuple[str, ...] = ()
    phrases: Dict[str, str] = field(default_factory=dict)

    def clip_text(self, name: str, institution: str, assistant: str, website: str) -> str:
        """Render one reflex phrase for a given institution."""
        return self.phrases[name].format(
            institution=institution, assistant=assistant, website=website
        )


def _lang(code, name, native, sarvam, whisper, greetings, questions, phrases):
    return Language(
        code=code, name=name, native=native, sarvam=sarvam, whisper=whisper,
        greetings=frozenset(g.lower() for g in greetings),
        questions=tuple(questions), phrases=phrases,
    )


LANGUAGES: Dict[str, Language] = {

    "ml": _lang(
        "ml", "Malayalam", "മലയാളം", "ml-IN", "ml",
        ["ഹലോ", "നമസ്കാരം", "ഹായ്", "hello", "hi"],
        ["എന്തൊക്കെ കോഴ്‌സുകൾ ഉണ്ട്?", "ഫീസ് എത്രയാണ്?",
         "കട്ട് ഓഫ് റാങ്ക് എത്രയാണ്?", "പ്ലേസ്മെന്റ് എങ്ങനെയുണ്ട്?"],
        {
            # Case suffixes attach to the native word "helpline", never to the
            # institution's own name -- that keeps the grammar correct no
            # matter what a college puts in institution.yaml.
            "welcome": "നമസ്കാരം, {institution} അഡ്മിഷൻ ഹെൽപ്‌ലൈനിലേക്ക് സ്വാഗതം. ഞാൻ {assistant}, നിങ്ങളുടെ അഡ്മിഷൻ അസിസ്റ്റന്റ്. എനിക്ക് എങ്ങനെ സഹായിക്കാനാകും?",
            "intro": "ഹലോ, ഞാൻ {assistant}. എന്ത് വിവരമാണ് അറിയേണ്ടത്?",
            "error": "ക്ഷമിക്കണം, നിങ്ങൾ പറഞ്ഞത് എനിക്ക് വ്യക്തമായില്ല. ഒന്നുകൂടി പറയാമോ?",
            "fallback": "ക്ഷമിക്കണം, ആ വിവരം ഇപ്പോൾ എന്റെ കൈവശമില്ല. ദയവായി {website} സന്ദർശിക്കുക.",
            "wait1": "ഒന്ന് നിൽക്കൂ, ഞാൻ അതൊന്ന് പരിശോധിക്കട്ടെ.",
            "wait2": "ഒരു നിമിഷം, ഞാൻ വിവരങ്ങൾ നോക്കുകയാണ്.",
            "wait3": "ശരി, ഞാൻ അതൊന്ന് നോക്കട്ടെ.",
        },
    ),

    "hi": _lang(
        "hi", "Hindi", "हिन्दी", "hi-IN", "hi",
        ["नमस्ते", "नमस्कार", "हैलो", "हाय", "hello", "hi"],
        ["कौन से कोर्स उपलब्ध हैं?", "फीस कितनी है?",
         "कट ऑफ रैंक क्या है?", "प्लेसमेंट कैसा है?"],
        {
            "welcome": "नमस्ते, {institution} एडमिशन हेल्पलाइन में आपका स्वागत है। मैं {assistant} हूँ, आपकी एडमिशन असिस्टेंट। मैं आपकी कैसे मदद कर सकती हूँ?",
            "intro": "नमस्ते, मैं {assistant} हूँ। आप क्या जानना चाहेंगे?",
            "error": "माफ़ कीजिए, मैं समझ नहीं पाई। क्या आप दोबारा कह सकते हैं?",
            "fallback": "माफ़ कीजिए, वह जानकारी मेरे पास नहीं है। कृपया {website} देखें।",
            "wait1": "एक मिनट, मैं देखती हूँ।",
            "wait2": "थोड़ा रुकिए, मैं जानकारी देख रही हूँ।",
            "wait3": "ठीक है, मैं इसे देखती हूँ।",
        },
    ),

    "ta": _lang(
        "ta", "Tamil", "தமிழ்", "ta-IN", "ta",
        ["வணக்கம்", "ஹலோ", "ஹாய்", "hello", "hi"],
        ["என்ன படிப்புகள் உள்ளன?", "கட்டணம் எவ்வளவு?",
         "கட் ஆஃப் ரேங்க் என்ன?", "வேலைவாய்ப்பு எப்படி இருக்கிறது?"],
        {
            "welcome": "வணக்கம், {institution} சேர்க்கை உதவி மையத்திற்கு வரவேற்கிறோம். நான் {assistant}, உங்கள் சேர்க்கை உதவியாளர். நான் எப்படி உதவ முடியும்?",
            "intro": "வணக்கம், நான் {assistant}. என்ன தெரிந்து கொள்ள விரும்புகிறீர்கள்?",
            "error": "மன்னிக்கவும், நீங்கள் சொன்னது எனக்குப் புரியவில்லை. மீண்டும் சொல்ல முடியுமா?",
            "fallback": "மன்னிக்கவும், அந்தத் தகவல் என்னிடம் இல்லை. தயவுசெய்து {website} ஐப் பார்க்கவும்.",
            "wait1": "ஒரு நிமிடம், நான் பார்க்கிறேன்.",
            "wait2": "கொஞ்சம் பொறுங்கள், தகவலைப் பார்க்கிறேன்.",
            "wait3": "சரி, நான் அதைப் பார்க்கிறேன்.",
        },
    ),

    "te": _lang(
        "te", "Telugu", "తెలుగు", "te-IN", "te",
        ["నమస్కారం", "హలో", "హాయ్", "hello", "hi"],
        ["ఏ కోర్సులు అందుబాటులో ఉన్నాయి?", "ఫీజు ఎంత?",
         "కట్ ఆఫ్ ర్యాంక్ ఎంత?", "ప్లేస్‌మెంట్ ఎలా ఉంది?"],
        {
            "welcome": "నమస్కారం, {institution} అడ్మిషన్ హెల్ప్‌లైన్‌కు స్వాగతం. నేను {assistant}, మీ అడ్మిషన్ అసిస్టెంట్. నేను ఎలా సహాయం చేయగలను?",
            "intro": "నమస్కారం, నేను {assistant}. మీరు ఏమి తెలుసుకోవాలనుకుంటున్నారు?",
            "error": "క్షమించండి, మీరు చెప్పింది నాకు అర్థం కాలేదు. మళ్ళీ చెప్పగలరా?",
            "fallback": "క్షమించండి, ఆ సమాచారం నా దగ్గర లేదు. దయచేసి {website} చూడండి.",
            "wait1": "ఒక్క నిమిషం, నేను చూస్తాను.",
            "wait2": "కొంచెం ఆగండి, నేను సమాచారం చూస్తున్నాను.",
            "wait3": "సరే, నేను దాన్ని చూస్తాను.",
        },
    ),

    "kn": _lang(
        "kn", "Kannada", "ಕನ್ನಡ", "kn-IN", "kn",
        ["ನಮಸ್ಕಾರ", "ಹಲೋ", "ಹಾಯ್", "hello", "hi"],
        ["ಯಾವ ಕೋರ್ಸ್‌ಗಳಿವೆ?", "ಶುಲ್ಕ ಎಷ್ಟು?",
         "ಕಟ್ ಆಫ್ ರ್ಯಾಂಕ್ ಎಷ್ಟು?", "ಪ್ಲೇಸ್‌ಮೆಂಟ್ ಹೇಗಿದೆ?"],
        {
            "welcome": "ನಮಸ್ಕಾರ, {institution} ಪ್ರವೇಶ ಸಹಾಯವಾಣಿಗೆ ಸ್ವಾಗತ. ನಾನು {assistant}, ನಿಮ್ಮ ಪ್ರವೇಶ ಸಹಾಯಕಿ. ನಾನು ಹೇಗೆ ಸಹಾಯ ಮಾಡಬಹುದು?",
            "intro": "ನಮಸ್ಕಾರ, ನಾನು {assistant}. ನೀವು ಏನು ತಿಳಿಯಲು ಬಯಸುತ್ತೀರಿ?",
            "error": "ಕ್ಷಮಿಸಿ, ನೀವು ಹೇಳಿದ್ದು ನನಗೆ ಅರ್ಥವಾಗಲಿಲ್ಲ. ಮತ್ತೊಮ್ಮೆ ಹೇಳಬಹುದೇ?",
            "fallback": "ಕ್ಷಮಿಸಿ, ಆ ಮಾಹಿತಿ ನನ್ನ ಬಳಿ ಇಲ್ಲ. ದಯವಿಟ್ಟು {website} ನೋಡಿ.",
            "wait1": "ಒಂದು ನಿಮಿಷ, ನಾನು ನೋಡುತ್ತೇನೆ.",
            "wait2": "ಸ್ವಲ್ಪ ಇರಿ, ನಾನು ಮಾಹಿತಿ ನೋಡುತ್ತಿದ್ದೇನೆ.",
            "wait3": "ಸರಿ, ನಾನು ಅದನ್ನು ನೋಡುತ್ತೇನೆ.",
        },
    ),

    "bn": _lang(
        "bn", "Bengali", "বাংলা", "bn-IN", "bn",
        ["নমস্কার", "হ্যালো", "হাই", "hello", "hi"],
        ["কী কী কোর্স আছে?", "ফি কত?",
         "কাট অফ র‍্যাঙ্ক কত?", "প্লেসমেন্ট কেমন?"],
        {
            "welcome": "নমস্কার, {institution} ভর্তি হেল্পলাইনে আপনাকে স্বাগতম। আমি {assistant}, আপনার ভর্তি সহকারী। আমি কীভাবে সাহায্য করতে পারি?",
            "intro": "নমস্কার, আমি {assistant}। আপনি কী জানতে চান?",
            "error": "দুঃখিত, আপনি যা বললেন তা আমি বুঝতে পারিনি। আবার বলবেন?",
            "fallback": "দুঃখিত, সেই তথ্য আমার কাছে নেই। অনুগ্রহ করে {website} দেখুন।",
            "wait1": "এক মিনিট, আমি দেখছি।",
            "wait2": "একটু অপেক্ষা করুন, আমি তথ্য দেখছি।",
            "wait3": "ঠিক আছে, আমি সেটা দেখছি।",
        },
    ),

    "mr": _lang(
        "mr", "Marathi", "मराठी", "mr-IN", "mr",
        ["नमस्कार", "हॅलो", "हाय", "hello", "hi"],
        ["कोणते कोर्स उपलब्ध आहेत?", "फी किती आहे?",
         "कट ऑफ रँक किती आहे?", "प्लेसमेंट कसे आहे?"],
        {
            "welcome": "नमस्कार, {institution} प्रवेश हेल्पलाइनमध्ये आपले स्वागत आहे. मी {assistant}, तुमची प्रवेश सहाय्यक. मी कशी मदत करू शकते?",
            "intro": "नमस्कार, मी {assistant}. तुम्हाला काय जाणून घ्यायचे आहे?",
            "error": "क्षमस्व, तुम्ही काय म्हणालात ते मला समजले नाही. पुन्हा सांगाल का?",
            "fallback": "क्षमस्व, ती माहिती माझ्याकडे नाही. कृपया {website} पहा.",
            "wait1": "एक मिनिट, मी बघते.",
            "wait2": "थोडं थांबा, मी माहिती बघते आहे.",
            "wait3": "ठीक आहे, मी ते बघते.",
        },
    ),

    "gu": _lang(
        "gu", "Gujarati", "ગુજરાતી", "gu-IN", "gu",
        ["નમસ્તે", "હેલો", "હાય", "hello", "hi"],
        ["કયા કોર્સ ઉપલબ્ધ છે?", "ફી કેટલી છે?",
         "કટ ઓફ રેન્ક કેટલો છે?", "પ્લેસમેન્ટ કેવું છે?"],
        {
            "welcome": "નમસ્તે, {institution} પ્રવેશ હેલ્પલાઇનમાં આપનું સ્વાગત છે. હું {assistant} છું, તમારી પ્રવેશ સહાયક. હું કેવી રીતે મદદ કરી શકું?",
            "intro": "નમસ્તે, હું {assistant} છું. તમે શું જાણવા માંગો છો?",
            "error": "માફ કરશો, તમે જે કહ્યું તે મને સમજાયું નહીં. ફરીથી કહેશો?",
            "fallback": "માફ કરશો, તે માહિતી મારી પાસે નથી. કૃપા કરીને {website} જુઓ.",
            "wait1": "એક મિનિટ, હું જોઉં છું.",
            "wait2": "થોડી વાર થોભો, હું માહિતી જોઈ રહી છું.",
            "wait3": "ઠીક છે, હું તે જોઉં છું.",
        },
    ),

    "pa": _lang(
        "pa", "Punjabi", "ਪੰਜਾਬੀ", "pa-IN", "pa",
        ["ਸਤ ਸ੍ਰੀ ਅਕਾਲ", "ਹੈਲੋ", "ਹਾਇ", "hello", "hi"],
        ["ਕਿਹੜੇ ਕੋਰਸ ਉਪਲਬਧ ਹਨ?", "ਫੀਸ ਕਿੰਨੀ ਹੈ?",
         "ਕੱਟ ਆਫ ਰੈਂਕ ਕਿੰਨਾ ਹੈ?", "ਪਲੇਸਮੈਂਟ ਕਿਵੇਂ ਹੈ?"],
        {
            "welcome": "ਸਤ ਸ੍ਰੀ ਅਕਾਲ, {institution} ਦਾਖਲਾ ਹੈਲਪਲਾਈਨ ਵਿੱਚ ਤੁਹਾਡਾ ਸੁਆਗਤ ਹੈ। ਮੈਂ {assistant} ਹਾਂ, ਤੁਹਾਡੀ ਦਾਖਲਾ ਸਹਾਇਕ। ਮੈਂ ਕਿਵੇਂ ਮਦਦ ਕਰ ਸਕਦੀ ਹਾਂ?",
            "intro": "ਸਤ ਸ੍ਰੀ ਅਕਾਲ, ਮੈਂ {assistant} ਹਾਂ। ਤੁਸੀਂ ਕੀ ਜਾਣਨਾ ਚਾਹੁੰਦੇ ਹੋ?",
            "error": "ਮਾਫ਼ ਕਰਨਾ, ਤੁਸੀਂ ਜੋ ਕਿਹਾ ਮੈਨੂੰ ਸਮਝ ਨਹੀਂ ਆਇਆ। ਦੁਬਾਰਾ ਕਹੋਗੇ?",
            "fallback": "ਮਾਫ਼ ਕਰਨਾ, ਉਹ ਜਾਣਕਾਰੀ ਮੇਰੇ ਕੋਲ ਨਹੀਂ ਹੈ। ਕਿਰਪਾ ਕਰਕੇ {website} ਵੇਖੋ।",
            "wait1": "ਇੱਕ ਮਿੰਟ, ਮੈਂ ਵੇਖਦੀ ਹਾਂ।",
            "wait2": "ਥੋੜ੍ਹਾ ਰੁਕੋ, ਮੈਂ ਜਾਣਕਾਰੀ ਵੇਖ ਰਹੀ ਹਾਂ।",
            "wait3": "ਠੀਕ ਹੈ, ਮੈਂ ਉਹ ਵੇਖਦੀ ਹਾਂ।",
        },
    ),

    # Odia: Sarvam wants od-IN; or-IN is rejected. Whisper wants `or`.
    "or": _lang(
        "or", "Odia", "ଓଡ଼ିଆ", "od-IN", "or",
        ["ନମସ୍କାର", "ହେଲୋ", "ହାଏ", "hello", "hi"],
        ["କେଉଁ କୋର୍ସ ଉପଲବ୍ଧ?", "ଫି କେତେ?",
         "କଟ୍ ଅଫ୍ ର୍ୟାଙ୍କ କେତେ?", "ପ୍ଲେସମେଣ୍ଟ କେମିତି?"],
        {
            "welcome": "ନମସ୍କାର, {institution} ଆଡମିଶନ ହେଲ୍ପଲାଇନକୁ ସ୍ୱାଗତ। ମୁଁ {assistant}, ଆପଣଙ୍କ ଆଡମିଶନ ସହାୟିକା। ମୁଁ କିପରି ସାହାଯ୍ୟ କରିପାରିବି?",
            "intro": "ନମସ୍କାର, ମୁଁ {assistant}। ଆପଣ କଣ ଜାଣିବାକୁ ଚାହୁଁଛନ୍ତି?",
            "error": "କ୍ଷମା କରନ୍ତୁ, ଆପଣ ଯାହା କହିଲେ ମୁଁ ବୁଝିପାରିଲି ନାହିଁ। ପୁଣିଥରେ କହିବେ କି?",
            "fallback": "କ୍ଷମା କରନ୍ତୁ, ସେହି ସୂଚନା ମୋ ପାଖରେ ନାହିଁ। ଦୟାକରି {website} ଦେଖନ୍ତୁ।",
            "wait1": "ଏକ ମିନିଟ୍, ମୁଁ ଦେଖୁଛି।",
            "wait2": "ଟିକେ ଅପେକ୍ଷା କରନ୍ତୁ, ମୁଁ ସୂଚନା ଦେଖୁଛି।",
            "wait3": "ଠିକ ଅଛି, ମୁଁ ତାହା ଦେଖୁଛି।",
        },
    ),

    "en": _lang(
        "en", "English", "English", "en-IN", "en",
        ["hello", "hi", "hey", "good morning", "good evening"],
        ["What courses are offered?", "What are the fees?",
         "What is the cut-off rank?", "How are the placements?"],
        {
            "welcome": "Hello, and welcome to the {institution} admissions helpline. I am {assistant}, your admissions assistant. How can I help you?",
            "intro": "Hello, I am {assistant}. What would you like to know?",
            "error": "Sorry, I did not catch that. Could you say it again?",
            "fallback": "Sorry, I do not have that information right now. Please check {website}.",
            "wait1": "One moment, let me check that.",
            "wait2": "Just a second, I am looking that up.",
            "wait3": "Alright, let me take a look.",
        },
    ),
}

FALLBACK_CODE = "en"


def get(code: str) -> Language:
    """Look up a language, falling back to English rather than raising --
    an unknown code from a query string must never kill a session."""
    return LANGUAGES.get((code or "").strip().lower()) or LANGUAGES[FALLBACK_CODE]


def is_supported(code: str) -> bool:
    return (code or "").strip().lower() in LANGUAGES


def as_options() -> list:
    """Serialisable list for the browser's language picker."""
    return [
        {"code": l.code, "name": l.name, "native": l.native, "questions": list(l.questions)}
        for l in LANGUAGES.values()
    ]
