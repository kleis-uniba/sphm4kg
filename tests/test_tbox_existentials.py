"""
Unit test: memberships in ∃p.⊤ entailed by TBox axioms with an anonymous filler
(not materialised as triples) are recovered by MBM/kg_data.py.

    python3 tests/test_tbox_existentials.py
"""

import os
import sys
import tempfile
from pathlib import Path

NS = "http://example.org/t#"
OWL_FILE = f"""<?xml version="1.0"?>
<rdf:RDF xmlns="{NS}" xml:base="http://example.org/t"
 xmlns:owl="http://www.w3.org/2002/07/owl#"
 xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
 xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#"
 xmlns:xsd="http://www.w3.org/2001/XMLSchema#">
<owl:Ontology rdf:about="http://example.org/t"/>
<owl:Class rdf:about="{NS}A"/>  <owl:Class rdf:about="{NS}A2"/> <owl:Class rdf:about="{NS}B"/>
<owl:Class rdf:about="{NS}C"/>  <owl:Class rdf:about="{NS}D"/>  <owl:Class rdf:about="{NS}E"/>
<owl:Class rdf:about="{NS}F"/>  <owl:Class rdf:about="{NS}G"/>  <owl:Class rdf:about="{NS}H"/>
<owl:ObjectProperty rdf:about="{NS}p"/>
<owl:ObjectProperty rdf:about="{NS}q"/>
<owl:ObjectProperty rdf:about="{NS}sub"><rdfs:subPropertyOf rdf:resource="{NS}sup"/></owl:ObjectProperty>
<owl:ObjectProperty rdf:about="{NS}sup"/>
<owl:ObjectProperty rdf:about="{NS}r"/>
<owl:DatatypeProperty rdf:about="{NS}d"/>

<!-- A ⊑ ∃p.B ; A2 ⊑ A (inherits through the class hierarchy) -->
<rdf:Description rdf:about="{NS}A"><rdfs:subClassOf><owl:Restriction>
  <owl:onProperty rdf:resource="{NS}p"/><owl:someValuesFrom rdf:resource="{NS}B"/>
</owl:Restriction></rdfs:subClassOf></rdf:Description>
<rdf:Description rdf:about="{NS}A2"><rdfs:subClassOf rdf:resource="{NS}A"/></rdf:Description>
<!-- C ≡ D ⊓ ∃q.⊤ -->
<rdf:Description rdf:about="{NS}C"><owl:equivalentClass><owl:Class><owl:intersectionOf rdf:parseType="Collection">
  <rdf:Description rdf:about="{NS}D"/>
  <owl:Restriction><owl:onProperty rdf:resource="{NS}q"/><owl:someValuesFrom rdf:resource="http://www.w3.org/2002/07/owl#Thing"/></owl:Restriction>
</owl:intersectionOf></owl:Class></owl:equivalentClass></rdf:Description>
<!-- E ⊑ ≥1 sub  (and sub ⊑ sup: E must get ∃sub.⊤ and ∃sup.⊤) -->
<rdf:Description rdf:about="{NS}E"><rdfs:subClassOf><owl:Restriction>
  <owl:onProperty rdf:resource="{NS}sub"/><owl:minCardinality rdf:datatype="http://www.w3.org/2001/XMLSchema#nonNegativeInteger">1</owl:minCardinality>
</owl:Restriction></rdfs:subClassOf></rdf:Description>
<!-- F ⊑ ∃r⁻.⊤ -->
<rdf:Description rdf:about="{NS}F"><rdfs:subClassOf><owl:Restriction>
  <owl:onProperty><rdf:Description><owl:inverseOf rdf:resource="{NS}r"/></rdf:Description></owl:onProperty>
  <owl:someValuesFrom rdf:resource="http://www.w3.org/2002/07/owl#Thing"/>
</owl:Restriction></rdfs:subClassOf></rdf:Description>
<!-- G ⊑ ∃d.Literal (data property) -->
<rdf:Description rdf:about="{NS}G"><rdfs:subClassOf><owl:Restriction>
  <owl:onProperty rdf:resource="{NS}d"/><owl:someValuesFrom rdf:resource="http://www.w3.org/2000/01/rdf-schema#Literal"/>
</owl:Restriction></rdfs:subClassOf></rdf:Description>
<!-- H ⊑ ≤1 p and H ⊑ ≥0 q : must NOT imply anything -->
<rdf:Description rdf:about="{NS}H"><rdfs:subClassOf><owl:Restriction>
  <owl:onProperty rdf:resource="{NS}p"/><owl:maxCardinality rdf:datatype="http://www.w3.org/2001/XMLSchema#nonNegativeInteger">1</owl:maxCardinality>
</owl:Restriction></rdfs:subClassOf><rdfs:subClassOf><owl:Restriction>
  <owl:onProperty rdf:resource="{NS}q"/><owl:minCardinality rdf:datatype="http://www.w3.org/2001/XMLSchema#nonNegativeInteger">0</owl:minCardinality>
</owl:Restriction></rdfs:subClassOf></rdf:Description>

<!-- ABox (materialised types, NO p/q/sub/r/d triples for the typed individuals) -->
<owl:NamedIndividual rdf:about="{NS}a"><rdf:type rdf:resource="{NS}A"/></owl:NamedIndividual>
<owl:NamedIndividual rdf:about="{NS}a2"><rdf:type rdf:resource="{NS}A2"/><rdf:type rdf:resource="{NS}A"/></owl:NamedIndividual>
<owl:NamedIndividual rdf:about="{NS}c"><rdf:type rdf:resource="{NS}C"/><rdf:type rdf:resource="{NS}D"/></owl:NamedIndividual>
<owl:NamedIndividual rdf:about="{NS}e"><rdf:type rdf:resource="{NS}E"/></owl:NamedIndividual>
<owl:NamedIndividual rdf:about="{NS}f"><rdf:type rdf:resource="{NS}F"/></owl:NamedIndividual>
<owl:NamedIndividual rdf:about="{NS}g"><rdf:type rdf:resource="{NS}G"/></owl:NamedIndividual>
<owl:NamedIndividual rdf:about="{NS}h"><rdf:type rdf:resource="{NS}H"/></owl:NamedIndividual>
<owl:NamedIndividual rdf:about="{NS}x"><rdf:type rdf:resource="{NS}B"/><p rdf:resource="{NS}y"/></owl:NamedIndividual>
<owl:NamedIndividual rdf:about="{NS}y"><rdf:type rdf:resource="{NS}B"/></owl:NamedIndividual>
</rdf:RDF>
"""

EXPECTED = {  # individual -> ∃ features that must be 1
    "a": {"Some_p_range"}, "a2": {"Some_p_range"}, "c": {"Some_q_range"},
    "e": {"Some_sub_range", "Some_sup_range"}, "f": {"Some_inv_r"}, "g": {"Some_d_range"},
    "h": set(), "x": {"Some_p_range"}, "y": {"Some_inv_p"},
}


def main():
    tmp = Path(tempfile.mkdtemp())
    os.environ["SPHM_DATA_DIR"] = str(tmp)
    (tmp / "jdset").mkdir()
    (tmp / "jdset" / "TBOX_TEST.owl").write_text(OWL_FILE, encoding="utf-8")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from MBM.datasets import get_dataset
    from MBM.kg_data import ExtractionOptions, load_kg

    ds = load_kg(get_dataset("tbox_test"), ExtractionOptions(True, True, True))
    X = ds.X.toarray()
    names = [f.name for f in ds.features]
    errors = 0
    for i, iri in enumerate(ds.individuals):
        ind = iri.rsplit("#", 1)[1]
        got = {n for n, v in zip(names, X[i]) if v and n.startswith("Some_")}
        if got != EXPECTED[ind]:
            errors += 1
            print(f"FAIL {ind}: got {sorted(got)}, expected {sorted(EXPECTED[ind])}")
    print("provenance:", ds.provenance["tbox_existential_axioms"],
          ds.provenance["tbox_existential_memberships_added"])
    print("TBOX EXISTENTIAL TEST", "OK" if errors == 0 else f"FAILED ({errors})")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
