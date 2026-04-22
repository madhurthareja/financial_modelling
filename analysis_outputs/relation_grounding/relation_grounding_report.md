# Relation Grounding Report

This experiment checks whether price-derived features can recover KG edges and relation types.

- Ordered pairs evaluated: 9,900
- Positive KG edges in sample: 305
- Competitor pairs in sample: 149

## Binary edge recovery
- Accuracy: 0.7818
- Macro F1: 0.5234
- ROC AUC: 0.8518
- Average precision: 0.2558

## Competitor recovery
- Accuracy: 0.8126
- Macro F1: 0.5007
- ROC AUC: 0.8801
- Average precision: 0.2971

## Relation-type recovery
- Accuracy: 0.5783
- Macro F1: 0.1819
- Weighted F1: 0.7171
- Classes: Competitor,Customer,OTHER_KG_RELATION,Partnership,Supplier

## Top competitor predictions
| from_symbol | to_symbol | truth | pred | prob_Competitor |
| --- | --- | --- | --- | --- |
| MDLZ | PEP | Competitor | Competitor | 0.995181 |
| FOX | FOXA | OTHER_KG_RELATION | Competitor | 0.994516 |
| MDLZ | KHC | Competitor | Competitor | 0.991719 |
| PEP | KHC | Competitor | Competitor | 0.970794 |
| SPLK | PTON | OTHER_KG_RELATION | Competitor | 0.968611 |
| MDLZ | MNST | OTHER_KG_RELATION | Competitor | 0.963166 |
| ADBE | INTU | OTHER_KG_RELATION | Competitor | 0.951301 |
| CSX | WBA | OTHER_KG_RELATION | Competitor | 0.942527 |
| PANW | ZS | OTHER_KG_RELATION | Competitor | 0.936475 |
| TXN | OKTA | OTHER_KG_RELATION | Competitor | 0.936340 |
