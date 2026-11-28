"""Vytvoří kopii datové sady v „neviděném stylu“.
Každá věta, ve které pravidla našla léčbu, se přepíše parafrází, která se vyhýbá klíčovým slovům
pravidel (pevná banka níže, nikdy se nepřidává do slovníku pravidel). Štítky zůstávají stejné.
Simuluje to jinou nemocnici / jiný styl psaní lékaře.
"""
import sys, os, re, glob, random, shutil
import xml.etree.ElementTree as ET
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cdc_engine import parse_case, find_evidence

BANK = {  # krok -> parafráze BEZ klíčových slov pravidel
 "V": ["Pacient i přes veškerou snahu o resuscitaci v noci skonal.", "Konstatován zánik životních funkcí, příbuzní vyrozuměni."],
 "IV": ["Pacient přeložen na anesteziologicko-resuscitační oddělení.", "Pro zhoršení stavu převzat intenzivisty na resuscitační lůžko."],
 "IV:plíce": ["Pro hypoxemii nutné zajištění dýchacích cest a mechanická dechová podpora.", "Pacient napojen na dýchací přístroj, sedován."],
 "IV:ledviny": ["Pro anurii a stoupající retenční parametry zahájena náhrada funkce ledvin.", "Nutná kontinuální očišťovací metoda krve pro selhání ledvin."],
 "IV:oběh": ["Pro hypotenzi nutná kontinuální podpora oběhu katecholaminy.", "Oběh udržován jen za trvalé infuze presorické látky."],
 "IV:MODS": ["Rozvoj selhání více orgánových systémů současně.", "Stav komplikován současným selháním plic, ledvin a oběhu."],
 "III:CA": ["Pacient indikován k okamžité revizi dutiny břišní na operačním sále, v narkóze provedena laváž a drenáž.", "Na sále v narkóze otevřena dutina břišní, ošetřen zdroj a zavedeny drény."],
 "III:LA": ["Pod navigací zobrazovací metody a po místním umrtvení kůže zaveden drén do kolekce.", "Po lokálním znecitlivění punktována a drénována kolekce pod kontrolou sonografie."],
 "III:?": ["Gastroenterolog cestou úst zastavil krvácení klipy.", "Radiolog uzavřel krvácející tepnu cestou katétru."],
 "II": ["Nasazena antibiotika intravenózně dle kultivace.", "Pro anémii podány dvě jednotky krve.", "Zahájena celková nitrožilní výživa."],
 "I": ["Podány léky proti zvracení a horečce, iontová korekce.", "Ránu bylo nutné částečně otevřít na pokoji, denní převazy."],
}
ORDER = ["V", "IV:MODS", "IV:plíce", "IV:ledviny", "IV:oběh", "IV", "III:CA", "III:LA", "III:?", "II", "I"]

def restyle(src, dst, seed=0):
    rnd = random.Random(seed)
    tree = ET.parse(src); root = tree.getroot()
    meta, docs = parse_case(src)
    ev = [e for e in find_evidence(docs) if e["kind"] == "treatment"]
    by_doc = {}
    for e in ev:
        by_doc.setdefault(e["doc"], {}).setdefault((e["start"], e["end"]), set()).add(e["step"])
    # převést naše id dokumentů (d<i> podle pořadí prvků Document) zpět na prvky XML
    elems = root.find("Operation").findall("Document")
    for did, spans in by_doc.items():
        el = elems[int(did[1:])]; content = el.find("Content"); text = content.text or ""
        # jádro text ořízne; najít pozici oříznutého textu uvnitř původního
        shift = len(text) - len(text.lstrip())
        for (s, e), steps in sorted(spans.items(), reverse=True):
            if steps & {"III:LA", "III:CA"}: steps = steps - {"III:?"}
            parts = [rnd.choice(BANK[st]) for st in ORDER if st in steps]
            text = text[:s + shift] + " ".join(parts) + text[e + shift:]
        content.text = text
    tree.write(dst, encoding="UTF-8", xml_declaration=True)

def check_bank():
    import re
    from cdc_engine import RULES
    for st, phr in BANK.items():
        for p in phr:
            hit = [r[0] for r in RULES if re.search(r[3], p, re.I) and not (len(r) > 4 and re.search(r[4], p, re.I))]
            assert not hit, (p, hit)

if __name__ == "__main__":
    check_bank()
    src_dir, dst_dir = sys.argv[1], sys.argv[2]
    shutil.rmtree(dst_dir, ignore_errors=True); os.makedirs(dst_dir)
    for i, f in enumerate(sorted(glob.glob(os.path.join(src_dir, "*.xml")))):
        restyle(f, os.path.join(dst_dir, os.path.basename(f)), seed=i)
    print("přepsáno", len(os.listdir(dst_dir)), "případů ->", dst_dir)
