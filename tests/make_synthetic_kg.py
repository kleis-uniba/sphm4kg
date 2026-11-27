"""
Synthetic, MATERIALISED, LUBM-like knowledge graph in RDF/XML, used only by the
smoke tests (tests/smoke_test.sh). It mimics the structure of a JDSet file:
merged TBox + ABox, owl:NamedIndividual declarations, all entailed class
assertions (super-classes included) and sub-property assertions materialised,
plus an owl:imports that must NOT be followed by the loader.

    python3 tests/make_synthetic_kg.py OUT_DIR/jdset/SYNTH_UNI.owl --n 3000 --seed 0
"""

import argparse
import random
from pathlib import Path
from xml.sax.saxutils import escape

NS = "http://example.org/synth#"

TAXONOMY = {  # child -> parent
    "Person": None, "Student": "Person", "UndergraduateStudent": "Student",
    "GraduateStudent": "Student", "Employee": "Person", "Faculty": "Employee",
    "Professor": "Faculty", "FullProfessor": "Professor", "AssociateProfessor": "Professor",
    "AssistantProfessor": "Professor", "Lecturer": "Faculty", "AdministrativeStaff": "Employee",
    "TeachingAssistant": "Person", "ResearchAssistant": "Person",
    "Organization": None, "University": "Organization", "Department": "Organization",
    "ResearchGroup": "Organization", "Publication": None, "Article": "Publication",
    "Book": "Publication", "Course": None, "GraduateCourse": "Course",
}
# research topics: overlapping, non-hierarchical classes (rich co-occurrences)
TOPICS = [f"Topic{i}" for i in range(12)]
for _t in TOPICS:
    TAXONOMY[_t] = None
SUBPROPS = {"worksFor": "memberOf", "headOf": "worksFor", "doctoralDegreeFrom": "degreeFrom",
            "undergraduateDegreeFrom": "degreeFrom", "mastersDegreeFrom": "degreeFrom"}
PROPS = ["memberOf", "worksFor", "headOf", "advisor", "takesCourse", "teacherOf",
         "teachingAssistantOf", "publicationAuthor", "degreeFrom", "doctoralDegreeFrom",
         "undergraduateDegreeFrom", "mastersDegreeFrom", "subOrganizationOf"]


def ancestors(c):
    out = []
    while c is not None:
        out.append(c)
        c = TAXONOMY[c]
    return out


def superprops(p):
    out = [p]
    while p in SUBPROPS:
        p = SUBPROPS[p]
        out.append(p)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rnd = random.Random(a.seed)

    types, facts, datas = {}, set(), []

    def new(kind, i):
        iri = f"{kind.lower()}{i}"
        types[iri] = set(ancestors(kind))
        return iri

    unis = [new("University", i) for i in range(5)]
    depts = [new("Department", i) for i in range(30)]
    groups = [new("ResearchGroup", i) for i in range(40)]
    courses = [new(rnd.choice(["Course", "GraduateCourse"]), i) for i in range(150)]
    for d in depts:
        facts.add((d, "subOrganizationOf", rnd.choice(unis)))
    for g in groups:
        facts.add((g, "subOrganizationOf", rnd.choice(depts)))

    n_people = int(a.n * 0.8)
    kinds = (["UndergraduateStudent"] * 45 + ["GraduateStudent"] * 20 + ["FullProfessor"] * 4 +
             ["AssociateProfessor"] * 5 + ["AssistantProfessor"] * 6 + ["Lecturer"] * 8 +
             ["AdministrativeStaff"] * 6 + ["Person"] * 6)
    people = []
    for i in range(n_people):
        k = rnd.choice(kinds)
        p = new(k, i)
        people.append((p, k))
    profs = [p for p, k in people if "Professor" in types[p]]
    for p, k in people:
        T = types[p]
        if "Student" in T:
            facts.add((p, "memberOf", rnd.choice(depts)))
            for _ in range(rnd.randint(1, 4)):
                facts.add((p, "takesCourse", rnd.choice(courses)))
            if k == "GraduateStudent":
                facts.add((p, "undergraduateDegreeFrom", rnd.choice(unis)))
                if rnd.random() < 0.8:
                    facts.add((p, "advisor", rnd.choice(profs)))
                if rnd.random() < 0.3:
                    T.add("TeachingAssistant")
                    facts.add((p, "teachingAssistantOf", rnd.choice(courses)))
                if rnd.random() < 0.3:
                    T.add("ResearchAssistant")
                    facts.add((p, "memberOf", rnd.choice(groups)))
        if "Faculty" in T:
            facts.add((p, "worksFor", rnd.choice(depts)))
            facts.add((p, "teacherOf", rnd.choice(courses)))
            facts.add((p, "undergraduateDegreeFrom", rnd.choice(unis)))
            if "Professor" in T or rnd.random() < 0.3:
                facts.add((p, "doctoralDegreeFrom", rnd.choice(unis)))
            if rnd.random() < 0.4:
                facts.add((p, "mastersDegreeFrom", rnd.choice(unis)))
            if k == "FullProfessor" and rnd.random() < 0.3:
                facts.add((p, "headOf", rnd.choice(depts)))
        if k == "AdministrativeStaff":
            facts.add((p, "worksFor", rnd.choice(depts)))
        if "Faculty" in T or k == "GraduateStudent":
            base = rnd.randrange(len(TOPICS))
            for j in range(len(TOPICS)):
                # correlated topics: neighbours of a "main" topic are likelier
                if rnd.random() < (0.6 if j == base else 0.25 if abs(j - base) == 1 else 0.05):
                    T.add(TOPICS[j])
        if "Person" in T and rnd.random() < 0.5:
            datas.append((p, "emailAddress", f"{p}@example.org"))
    pubs = [new(rnd.choice(["Article", "Book", "Publication"]), i) for i in range(a.n - n_people)]
    authors = [p for p, _ in people if "Faculty" in types[p] or "GraduateStudent" in types[p]]
    for pub in pubs:
        for _ in range(rnd.randint(1, 3)):
            facts.add((pub, "publicationAuthor", rnd.choice(authors)))

    # materialise super-properties
    for s, p, o in list(facts):
        for q in superprops(p):
            facts.add((s, q, o))

    out = [
        '<?xml version="1.0"?>',
        '<rdf:RDF xmlns="http://example.org/synth#" xml:base="http://example.org/synth"',
        ' xmlns:owl="http://www.w3.org/2002/07/owl#"',
        ' xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"',
        ' xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#"',
        ' xmlns:xsd="http://www.w3.org/2001/XMLSchema#">',
        '<owl:Ontology rdf:about="http://example.org/synth">',
        '  <owl:imports rdf:resource="http://unreachable.invalid/ontology.owl"/>',
        '</owl:Ontology>',
    ]
    for c, parent in TAXONOMY.items():
        out.append(f'<owl:Class rdf:about="{NS}{c}">')
        if parent:
            out.append(f'  <rdfs:subClassOf rdf:resource="{NS}{parent}"/>')
        out.append("</owl:Class>")
    for p in PROPS:
        out.append(f'<owl:ObjectProperty rdf:about="{NS}{p}">')
        if p in SUBPROPS:
            out.append(f'  <rdfs:subPropertyOf rdf:resource="{NS}{SUBPROPS[p]}"/>')
        out.append("</owl:ObjectProperty>")
    out.append(f'<owl:DatatypeProperty rdf:about="{NS}emailAddress"/>')
    by_subject = {}
    for s, p, o in sorted(facts):
        by_subject.setdefault(s, []).append((p, o))
    for ind, T in sorted(types.items()):
        out.append(f'<owl:NamedIndividual rdf:about="{NS}{ind}">')
        for c in sorted(T):
            out.append(f'  <rdf:type rdf:resource="{NS}{c}"/>')
        for p, o in by_subject.get(ind, []):
            out.append(f'  <{p} rdf:resource="{NS}{o}"/>')
        out.append("</owl:NamedIndividual>")
    for s, p, v in datas:
        out.append(f'<rdf:Description rdf:about="{NS}{s}"><{p}>{escape(v)}</{p}></rdf:Description>')
    out.append("</rdf:RDF>")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {a.out}: {len(types)} individuals, {len(facts)} property assertions")


if __name__ == "__main__":
    main()
