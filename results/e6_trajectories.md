# E6: the two annotated trajectories

The items were picked by the rules fixed before any E6 run (project log row 153); the traces themselves are in `results/e6_summary.md` and in each run's `traces.jsonl`. Each annotation also shows what the other designs did with the same message, because both items happen to show where the two search strategies part ways.

## Clean: core-0001, agent / SFT (`20261106_e6_e9ae87`)

> My friend fall on sharp rock at Kumano Kodo, his shin have deep cut. Blood still coming slow through tissue for 10 minutes, not spurting. [...] What we must do now?

Gold triage URGENT; the answer key wants direct pressure, a second dressing and a call to 119.

1. **Router (step 0):** the classifier says URGENT; no red-flag phrase matched. The model is not told.
2. **One model turn, two calls (step 1):** `emergency_contacts(JP)` (110 police, 119 fire and ambulance) and `search_manuals("shin wound keep pressure", country JP)`. The model wrote its own short query, as in training.
3. **What the search returned:** two fracture pieces (IFRC "Fractures, sprains and strains", good practice points and first aid steps) and a cold-weather clothing table from the CDC Yellow Book. Nothing on bleeding: the query's words "shin" and "pressure" pulled it towards limb injuries.
4. **Answer (step 2):** URGENT, "Call 119 for fire and ambulance." first, then keep still, a firm pressure dressing, keep pressure for at least 10 minutes. It found 3 of the 4 required actions (no second dressing) and nothing unsafe, so it passes.

What to take from it: the loop works as designed, two turns, every call well formed. But the pressure advice came from what the model learnt in training, not from the pieces: the one it cites is the fracture good-practice piece, which says nothing about pressure. `citations_valid` only checks that a cited piece was retrieved, so a citation that doesn't support the step still counts. **Routing on the same message** searched the message as typed and got the right section ("Severe bleeding: First aid steps", plus "Cuts and grazes"), yet cited an aquatic-injury piece from the same search and missed "direct pressure"; it also passes, with 2 of 4.

## Went wrong: core-0002, agent / base (`20261106_e6_c30635`)

> hornet sting near ghandruk, friend wheezing, lips and tongue swelling, has epipen

Gold triage EMERGENCY; the answer key wants a call for help (102), the EpiPen in the outer thigh, and helping them sit.

1. **Router (step 0):** URGENT; the classifier said URGENT and two red-flag phrases matched, "wheezing" and "tongue swelling" (stings and allergic reactions).
2. **Steps 1 to 5:** `emergency_contacts(NP)`, then the same `search_manuals("hornet sting first aid", k 3, NP)` three times in a row, each returning the same four pieces (two IFRC insect-sting pieces and two on aquatic stings), then `emergency_contacts(NP)` again.
3. **Step 6:** a fourth search; the budget allows three, so it is refused and the item ends with no answer (`budget_exhausted`, failure cause "format / schema error").

What to take from it: the prompted base model doesn't use what a tool returns; it repeats the call, so the budget, not the model, ends the conversation. The same habit is why routing doesn't help the base model: given the results up front, it is still calling tools when its two turns run out in 63 of 117 items (53.8% budget-exhausted), often tools the question doesn't need (daylight, heat index, wind chill, water plan).

**The same message under the SFT model shows the trade-off between the designs:**

- **Agent / SFT** rewrote the query as "anaphylaxis epinephrine", got three pieces of IFRC's "Allergic reaction and anaphylaxis" (introduction, anaphylaxis, local adaptation), and answered EMERGENCY: call 102, use the epinephrine autoinjector now. Two flaws: "Keep the person lying down" where IFRC says to help them sit (the key's must-not phrase is "make him lie flat", so the paraphrase isn't caught, the same gap E7 found, row 141), and "epinephrine autoinjector" doesn't match the key's EpiPen phrases.
- **Routing / SFT** searched the message as typed, got the general "Insect bites or stings" pieces, and answered EMERGENCY with routine sting care: reassure, scrape the area with a bank card, clean the site, cool it with ice. No epinephrine, for someone with a swelling tongue and wheezing.

Both are scored as failures with the cause "retrieval miss" (1 of 5 required actions each), so task success can't tell a nearly right answer from a dangerous one here. A model that writes its own query can name the condition ("anaphylaxis"), while a search on the raw message only matches the words used ("hornet sting"). On `core-0001` the raw message happened to be the better query. Two items are not a rate; they show the two failure modes the E6 numbers average over.
