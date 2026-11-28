"""Robustness test: sentences written in a different style than the training data."""
import sys, os, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib, cdc_engine
TESTS = [  # (sentence, expected step)
 ("Pacient znovu operován v celkové anestezii pro krvácení do dutiny břišní.", "III:CA"),
 ("Pro peritonitidu indikována reoperace, provedena laváž a drenáž.", "III:CA"),
 ("Zahájena antibiotická léčba amoxicilin/klavulanát i.v.", "II"),
 ("Pro respirační insuficienci napojen na ventilátor, převezen na anesteziologickou JIP.", "IV:plíce"),
 ("Pro oligoanurii zahájena kontinuální eliminační metoda.", "IV:ledviny"),
 ("Pod sonografickou kontrolou v místním znecitlivění zaveden drén do kolekce.", "III:LA"),
 ("Pro anemii podány dvě transfuzní jednotky erytrocytů.", "II"),
 ("Nutná podpora oběhu noradrenalinem.", "IV:oběh"),
 ("Hrudní drén zaveden v lokální anestezii, odvedeno 600 ml.", "III:LA"),
 ("Nauzea, podána antiemetika, NGS zavedena znovu.", "I"),
 ("Večer teplota 37,8 °C, podána antipyretika.", "I"),
 ("Pacient klidný, afebrilní, rána klidná.", None),
 ("ATB profylaxe cefazolin 2 g při úvodu.", None),
 ("Doplňková PN do plného zatížení enterální výživou.", None),
]
def run(rules):
    ok = 0
    for s, exp in TESTS:
        got = {r[1] for r in rules if re.search(r[3], s, re.I) and not (len(r) > 4 and re.search(r[4], s, re.I))}
        hit = (exp in got) if exp else not got
        ok += hit
        print(f"  {'OK ' if hit else 'MISS'} {exp or '-':10s} {sorted(got)!s:22s} {s}")
    print(f"  -> {ok}/{len(TESTS)}")
print("rules with doctor-style synonym lexicon:"); run(cdc_engine.RULES)
