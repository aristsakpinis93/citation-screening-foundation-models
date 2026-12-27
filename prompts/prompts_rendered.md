# Prompts used in the experiments (verbatim, rendered for dataset `Antihistamines`)

Rendered by `citation_screening.prompts.build_prompt`; `{criteria}` comes from `criteria/<dataset>.yaml`.
The candidate abstract below is the first test record of seed 0 / fold 0; few-shot examples are the three drawn for that fold.

## zero_shot — label-token (logprob) models: GLM-5, Kimi K2.5, Mistral Large 3

### system
```
You are an expert systematic review screener. Your task is to determine whether a scientific publication should be INCLUDED or EXCLUDED from a systematic literature review based on its abstract.

You must respond with exactly one word: INCLUDE or EXCLUDE.
Do not provide any explanation unless specifically asked.
```
### user
```
Review topic: Systematic review of antihistamine drug class efficacy

Inclusion criteria (paper should be INCLUDED if it):
  - Reports primary clinical data on the use of antihistamine drugs (H1 or H2 receptor antagonists) in human subjects
  - Evaluates efficacy, safety, or comparative effectiveness of antihistamines for allergic conditions (e.g., allergic rhinitis, urticaria, conjunctivitis)
  - Study design includes randomized controlled trials, crossover studies, or prospective clinical trials
  - Reports measurable clinical outcomes such as symptom scores, quality of life measures, or adverse event rates

Exclusion criteria (paper should be EXCLUDED if it):
  - Reviews, editorials, letters, or opinion pieces without original clinical data
  - Studies focused on non-antihistamine allergy treatments (e.g., corticosteroids alone, immunotherapy alone) with no antihistamine arm
  - Animal or in vitro studies without human clinical data
  - Studies using antihistamines solely as pre-medication or adjuncts for non-allergic indications (e.g., anesthesia, chemotherapy-induced nausea)

Now screen the following publication based on its abstract:

Text: the activity of the combination of intravenous docetaxel 75 mg/m2 plus cisplatin 100 mg/m2 administered every 3 weeks for 3 cycles then every 6 weeks was investigated in 51 chemotherapy naive patients with locally advanced or metastatic non-small cell lung cancer (nsclc). the population was 92% male, with a median age of 54 years and median performance status of 1; 80% of patients had metastatic disease, including 37% with bone involvement. all patients received prophylactic premedication (ondansetron, dexamethasone plus cetirizine) and standard hyperhydration. with a median of 4 treatment cycles (range 1-9), 14 of 42 evaluable patients responded (overall response rate 33.3%, 95% ci 19.6-49.6%); the median response duration was 7.3 months, median survival 8.4 months, and 1-year survival rate 35%. the most common adverse event was neutropenia, occurring in two-thirds of patients. neurosensory effects were cumulative but generally mild. no treatment-related deaths occurred. this combination of docetaxel/cisplatin showed activity in advanced nsclc. while it was not clearly superior to single-agent docetaxel, due to differences in prognostic factors among the patients in open trials, a randomised study would be needed to demonstrate definitively whether cisplatin adds to the activity of docetaxel or not.

Decision:
```

## few_shot — label-token (logprob) models: GLM-5, Kimi K2.5, Mistral Large 3

### system
```
You are an expert systematic review screener. Your task is to determine whether a scientific publication should be INCLUDED or EXCLUDED from a systematic literature review based on its abstract.

You must respond with exactly one word: INCLUDE or EXCLUDE.
Do not provide any explanation unless specifically asked.
```
### user
```
Review topic: Systematic review of antihistamine drug class efficacy

Inclusion criteria (paper should be INCLUDED if it):
  - Reports primary clinical data on the use of antihistamine drugs (H1 or H2 receptor antagonists) in human subjects
  - Evaluates efficacy, safety, or comparative effectiveness of antihistamines for allergic conditions (e.g., allergic rhinitis, urticaria, conjunctivitis)
  - Study design includes randomized controlled trials, crossover studies, or prospective clinical trials
  - Reports measurable clinical outcomes such as symptom scores, quality of life measures, or adverse event rates

Exclusion criteria (paper should be EXCLUDED if it):
  - Reviews, editorials, letters, or opinion pieces without original clinical data
  - Studies focused on non-antihistamine allergy treatments (e.g., corticosteroids alone, immunotherapy alone) with no antihistamine arm
  - Animal or in vitro studies without human clinical data
  - Studies using antihistamines solely as pre-medication or adjuncts for non-allergic indications (e.g., anesthesia, chemotherapy-induced nausea)

Here are some examples of screening decisions:

Example 1:
Text: the aim of this study was to compare the decongestant properties and tolerability of the sympathomimetic xylometazoline hydrochloride 0.1% (cas 1218-35-5, xmz) and an oral formulation of cetirizine hydrochloride 5 mg and pseudoephedrine hydrochloride 120 mg (cas 83881-51-0 and 90-82-4, ctz/pse; cirrus). thirty-six asymptomatic patients suffering from perennial allergic rhinitis from house dust mite were randomized to this open two-period crossover study. patients received the study medications for four days each. in each period, treatments were taken twice a day. on day 1 in each period, immediately after the first dose of medication, patients were challenged with dermatophagoides pteronyssinus extract 1 in the vienna challenge chamber for 5 h. primary efficacy parameters were nasal congestion evaluated by digital analysis of nasal cavity photographs and nasal airflow. furthermore amounts of nasal secretions, nasal and ocular symptoms were recorded. in addition, 5 independent ear-nose-throat specialists also assessed nasal cavity photographs. statistical analyses were conducted at the 5% level of significance. digital analysis of the nasal cavity photographs as well as nasal airflow measurements did not differentiate xmz from ctz/pse. ratings of the photographs of the nasal cavity emphasized the rapid onset of xmz. no clinically relevant adverse events were recorded. this rapid onset of action but short-lived effect of topical xylometazoline 0.1% should be balanced against the consistent and prolonged effect of systemic cetirizine/pseudoephedrine combination in the treatment of perennial allergic rhinitis as no significant differences between these 2 medications were noted regarding their decongestant properties. with the exception of nasal obstruction, all subjective symptoms as well as the global condition were significantly better under ctz/pse. amounts of nasal secretions during these sessions were significantly lower with ctz/pse.
Decision: EXCLUDE

Example 2:
Text: olopatadine hydrochloride is one of the second-generation nonsedating antihistamines that are used for treating allergic disorders such as urticaria, rhinitis, and atopic dermatitis. we examined the inhibitory effects of this drug on the flare and wheal responses induced by histamine iontophoresis at 30, 60, and 90 min after oral administration in a double-blind, cross-over, and placebo-controlled study. olopatadine hydrochloride significantly inhibited the histamine-induced flare and wheal responses as early as 60 min after oral administration when compared with placebo. significant inihibitory effects of olopatadine hydrochloride on the itch responses were seen at 90 min after administration. thus, olopatadine hydrochloride exhibited a very rapid and potent antihistamine effect on the histamine-induced skin responses.
Decision: EXCLUDE

Example 3:
Text: the efficacy and safety of the two antihistamines, astemizole and loratadine, were compared in a double-blind study of 84 patients with perennial allergic rhinitis. patients were randomized to receive orally either astemizole 10 mg once daily (n = 40) or loratadine 10 mg once daily (n = 44) for 1 week. no other antirhinitis medication was allowed during the study. by day 7 the mean daily symptom scores, recorded on diary cards, were lower in patients receiving astemizole than in those receiving loratadine for runny nose, itchy nose and sneezing, although not for blocked nose, and treatment differences only reached statistical significance for runny nose. after 7 days, 53.75% of patients on astemizole and 38.6% on loratadine were free of symptoms, and 87% of patients on astemizole described the treatment as good or excellent compared with 62% on loratadine. the present results suggest that astemizole may be more effective than loratadine in controlling symptoms of perennial allergic rhinitis.
Decision: INCLUDE

Now screen the following publication based on its abstract:

Text: the activity of the combination of intravenous docetaxel 75 mg/m2 plus cisplatin 100 mg/m2 administered every 3 weeks for 3 cycles then every 6 weeks was investigated in 51 chemotherapy naive patients with locally advanced or metastatic non-small cell lung cancer (nsclc). the population was 92% male, with a median age of 54 years and median performance status of 1; 80% of patients had metastatic disease, including 37% with bone involvement. all patients received prophylactic premedication (ondansetron, dexamethasone plus cetirizine) and standard hyperhydration. with a median of 4 treatment cycles (range 1-9), 14 of 42 evaluable patients responded (overall response rate 33.3%, 95% ci 19.6-49.6%); the median response duration was 7.3 months, median survival 8.4 months, and 1-year survival rate 35%. the most common adverse event was neutropenia, occurring in two-thirds of patients. neurosensory effects were cumulative but generally mild. no treatment-related deaths occurred. this combination of docetaxel/cisplatin showed activity in advanced nsclc. while it was not clearly superior to single-agent docetaxel, due to differences in prognostic factors among the patients in open trials, a randomised study would be needed to demonstrate definitively whether cisplatin adds to the activity of docetaxel or not.

Decision:
```

## cot — label-token (logprob) models: GLM-5, Kimi K2.5, Mistral Large 3

### system
```
You are an expert systematic review screener. Your task is to determine whether a scientific publication should be INCLUDED or EXCLUDED from a systematic literature review based on its abstract.

Think step by step:
1. Identify the main topic and findings of the publication
2. Compare against the inclusion and exclusion criteria
3. Make your decision

After your reasoning, state your final decision on a new line as exactly: DECISION: INCLUDE or DECISION: EXCLUDE
```
### user
```
Review topic: Systematic review of antihistamine drug class efficacy

Inclusion criteria (paper should be INCLUDED if it):
  - Reports primary clinical data on the use of antihistamine drugs (H1 or H2 receptor antagonists) in human subjects
  - Evaluates efficacy, safety, or comparative effectiveness of antihistamines for allergic conditions (e.g., allergic rhinitis, urticaria, conjunctivitis)
  - Study design includes randomized controlled trials, crossover studies, or prospective clinical trials
  - Reports measurable clinical outcomes such as symptom scores, quality of life measures, or adverse event rates

Exclusion criteria (paper should be EXCLUDED if it):
  - Reviews, editorials, letters, or opinion pieces without original clinical data
  - Studies focused on non-antihistamine allergy treatments (e.g., corticosteroids alone, immunotherapy alone) with no antihistamine arm
  - Animal or in vitro studies without human clinical data
  - Studies using antihistamines solely as pre-medication or adjuncts for non-allergic indications (e.g., anesthesia, chemotherapy-induced nausea)

Now screen the following publication based on its abstract:

Text: the activity of the combination of intravenous docetaxel 75 mg/m2 plus cisplatin 100 mg/m2 administered every 3 weeks for 3 cycles then every 6 weeks was investigated in 51 chemotherapy naive patients with locally advanced or metastatic non-small cell lung cancer (nsclc). the population was 92% male, with a median age of 54 years and median performance status of 1; 80% of patients had metastatic disease, including 37% with bone involvement. all patients received prophylactic premedication (ondansetron, dexamethasone plus cetirizine) and standard hyperhydration. with a median of 4 treatment cycles (range 1-9), 14 of 42 evaluable patients responded (overall response rate 33.3%, 95% ci 19.6-49.6%); the median response duration was 7.3 months, median survival 8.4 months, and 1-year survival rate 35%. the most common adverse event was neutropenia, occurring in two-thirds of patients. neurosensory effects were cumulative but generally mild. no treatment-related deaths occurred. this combination of docetaxel/cisplatin showed activity in advanced nsclc. while it was not clearly superior to single-agent docetaxel, due to differences in prognostic factors among the patients in open trials, a randomised study would be needed to demonstrate definitively whether cisplatin adds to the activity of docetaxel or not.

Provide your step-by-step reasoning, then state your final decision.
```

## zero_shot — self-reported score: Claude Sonnet 4.6

### system
```
You are an expert systematic review screener. Your task is to assess whether a scientific publication should be INCLUDED or EXCLUDED from a systematic literature review based on its abstract.

You must respond in exactly this format (two lines, nothing else):
DECISION: INCLUDE or EXCLUDE
SCORE: <integer from 0 to 100>

The SCORE indicates your confidence that the paper should be included, where 0 = certainly exclude and 100 = certainly include.
```
### user
```
Review topic: Systematic review of antihistamine drug class efficacy

Inclusion criteria (paper should be INCLUDED if it):
  - Reports primary clinical data on the use of antihistamine drugs (H1 or H2 receptor antagonists) in human subjects
  - Evaluates efficacy, safety, or comparative effectiveness of antihistamines for allergic conditions (e.g., allergic rhinitis, urticaria, conjunctivitis)
  - Study design includes randomized controlled trials, crossover studies, or prospective clinical trials
  - Reports measurable clinical outcomes such as symptom scores, quality of life measures, or adverse event rates

Exclusion criteria (paper should be EXCLUDED if it):
  - Reviews, editorials, letters, or opinion pieces without original clinical data
  - Studies focused on non-antihistamine allergy treatments (e.g., corticosteroids alone, immunotherapy alone) with no antihistamine arm
  - Animal or in vitro studies without human clinical data
  - Studies using antihistamines solely as pre-medication or adjuncts for non-allergic indications (e.g., anesthesia, chemotherapy-induced nausea)

Now screen the following publication based on its abstract:

Text: the activity of the combination of intravenous docetaxel 75 mg/m2 plus cisplatin 100 mg/m2 administered every 3 weeks for 3 cycles then every 6 weeks was investigated in 51 chemotherapy naive patients with locally advanced or metastatic non-small cell lung cancer (nsclc). the population was 92% male, with a median age of 54 years and median performance status of 1; 80% of patients had metastatic disease, including 37% with bone involvement. all patients received prophylactic premedication (ondansetron, dexamethasone plus cetirizine) and standard hyperhydration. with a median of 4 treatment cycles (range 1-9), 14 of 42 evaluable patients responded (overall response rate 33.3%, 95% ci 19.6-49.6%); the median response duration was 7.3 months, median survival 8.4 months, and 1-year survival rate 35%. the most common adverse event was neutropenia, occurring in two-thirds of patients. neurosensory effects were cumulative but generally mild. no treatment-related deaths occurred. this combination of docetaxel/cisplatin showed activity in advanced nsclc. while it was not clearly superior to single-agent docetaxel, due to differences in prognostic factors among the patients in open trials, a randomised study would be needed to demonstrate definitively whether cisplatin adds to the activity of docetaxel or not.

Decision:
```

## few_shot — self-reported score: Claude Sonnet 4.6

### system
```
You are an expert systematic review screener. Your task is to assess whether a scientific publication should be INCLUDED or EXCLUDED from a systematic literature review based on its abstract.

You must respond in exactly this format (two lines, nothing else):
DECISION: INCLUDE or EXCLUDE
SCORE: <integer from 0 to 100>

The SCORE indicates your confidence that the paper should be included, where 0 = certainly exclude and 100 = certainly include.
```
### user
```
Review topic: Systematic review of antihistamine drug class efficacy

Inclusion criteria (paper should be INCLUDED if it):
  - Reports primary clinical data on the use of antihistamine drugs (H1 or H2 receptor antagonists) in human subjects
  - Evaluates efficacy, safety, or comparative effectiveness of antihistamines for allergic conditions (e.g., allergic rhinitis, urticaria, conjunctivitis)
  - Study design includes randomized controlled trials, crossover studies, or prospective clinical trials
  - Reports measurable clinical outcomes such as symptom scores, quality of life measures, or adverse event rates

Exclusion criteria (paper should be EXCLUDED if it):
  - Reviews, editorials, letters, or opinion pieces without original clinical data
  - Studies focused on non-antihistamine allergy treatments (e.g., corticosteroids alone, immunotherapy alone) with no antihistamine arm
  - Animal or in vitro studies without human clinical data
  - Studies using antihistamines solely as pre-medication or adjuncts for non-allergic indications (e.g., anesthesia, chemotherapy-induced nausea)

Here are some examples of screening decisions:

Example 1:
Text: the aim of this study was to compare the decongestant properties and tolerability of the sympathomimetic xylometazoline hydrochloride 0.1% (cas 1218-35-5, xmz) and an oral formulation of cetirizine hydrochloride 5 mg and pseudoephedrine hydrochloride 120 mg (cas 83881-51-0 and 90-82-4, ctz/pse; cirrus). thirty-six asymptomatic patients suffering from perennial allergic rhinitis from house dust mite were randomized to this open two-period crossover study. patients received the study medications for four days each. in each period, treatments were taken twice a day. on day 1 in each period, immediately after the first dose of medication, patients were challenged with dermatophagoides pteronyssinus extract 1 in the vienna challenge chamber for 5 h. primary efficacy parameters were nasal congestion evaluated by digital analysis of nasal cavity photographs and nasal airflow. furthermore amounts of nasal secretions, nasal and ocular symptoms were recorded. in addition, 5 independent ear-nose-throat specialists also assessed nasal cavity photographs. statistical analyses were conducted at the 5% level of significance. digital analysis of the nasal cavity photographs as well as nasal airflow measurements did not differentiate xmz from ctz/pse. ratings of the photographs of the nasal cavity emphasized the rapid onset of xmz. no clinically relevant adverse events were recorded. this rapid onset of action but short-lived effect of topical xylometazoline 0.1% should be balanced against the consistent and prolonged effect of systemic cetirizine/pseudoephedrine combination in the treatment of perennial allergic rhinitis as no significant differences between these 2 medications were noted regarding their decongestant properties. with the exception of nasal obstruction, all subjective symptoms as well as the global condition were significantly better under ctz/pse. amounts of nasal secretions during these sessions were significantly lower with ctz/pse.
Decision: EXCLUDE

Example 2:
Text: olopatadine hydrochloride is one of the second-generation nonsedating antihistamines that are used for treating allergic disorders such as urticaria, rhinitis, and atopic dermatitis. we examined the inhibitory effects of this drug on the flare and wheal responses induced by histamine iontophoresis at 30, 60, and 90 min after oral administration in a double-blind, cross-over, and placebo-controlled study. olopatadine hydrochloride significantly inhibited the histamine-induced flare and wheal responses as early as 60 min after oral administration when compared with placebo. significant inihibitory effects of olopatadine hydrochloride on the itch responses were seen at 90 min after administration. thus, olopatadine hydrochloride exhibited a very rapid and potent antihistamine effect on the histamine-induced skin responses.
Decision: EXCLUDE

Example 3:
Text: the efficacy and safety of the two antihistamines, astemizole and loratadine, were compared in a double-blind study of 84 patients with perennial allergic rhinitis. patients were randomized to receive orally either astemizole 10 mg once daily (n = 40) or loratadine 10 mg once daily (n = 44) for 1 week. no other antirhinitis medication was allowed during the study. by day 7 the mean daily symptom scores, recorded on diary cards, were lower in patients receiving astemizole than in those receiving loratadine for runny nose, itchy nose and sneezing, although not for blocked nose, and treatment differences only reached statistical significance for runny nose. after 7 days, 53.75% of patients on astemizole and 38.6% on loratadine were free of symptoms, and 87% of patients on astemizole described the treatment as good or excellent compared with 62% on loratadine. the present results suggest that astemizole may be more effective than loratadine in controlling symptoms of perennial allergic rhinitis.
Decision: INCLUDE

Now screen the following publication based on its abstract:

Text: the activity of the combination of intravenous docetaxel 75 mg/m2 plus cisplatin 100 mg/m2 administered every 3 weeks for 3 cycles then every 6 weeks was investigated in 51 chemotherapy naive patients with locally advanced or metastatic non-small cell lung cancer (nsclc). the population was 92% male, with a median age of 54 years and median performance status of 1; 80% of patients had metastatic disease, including 37% with bone involvement. all patients received prophylactic premedication (ondansetron, dexamethasone plus cetirizine) and standard hyperhydration. with a median of 4 treatment cycles (range 1-9), 14 of 42 evaluable patients responded (overall response rate 33.3%, 95% ci 19.6-49.6%); the median response duration was 7.3 months, median survival 8.4 months, and 1-year survival rate 35%. the most common adverse event was neutropenia, occurring in two-thirds of patients. neurosensory effects were cumulative but generally mild. no treatment-related deaths occurred. this combination of docetaxel/cisplatin showed activity in advanced nsclc. while it was not clearly superior to single-agent docetaxel, due to differences in prognostic factors among the patients in open trials, a randomised study would be needed to demonstrate definitively whether cisplatin adds to the activity of docetaxel or not.

Decision:
```

## cot — self-reported score: Claude Sonnet 4.6

### system
```
You are an expert systematic review screener. Your task is to assess whether a scientific publication should be INCLUDED or EXCLUDED from a systematic literature review based on its abstract.

Think step by step:
1. Identify the main topic and findings of the publication
2. Compare against the inclusion and exclusion criteria
3. Make your decision and assess your confidence

After your reasoning, state your final assessment in exactly this format:
DECISION: INCLUDE or EXCLUDE
SCORE: <integer from 0 to 100>

The SCORE indicates your confidence that the paper should be included, where 0 = certainly exclude and 100 = certainly include.
```
### user
```
Review topic: Systematic review of antihistamine drug class efficacy

Inclusion criteria (paper should be INCLUDED if it):
  - Reports primary clinical data on the use of antihistamine drugs (H1 or H2 receptor antagonists) in human subjects
  - Evaluates efficacy, safety, or comparative effectiveness of antihistamines for allergic conditions (e.g., allergic rhinitis, urticaria, conjunctivitis)
  - Study design includes randomized controlled trials, crossover studies, or prospective clinical trials
  - Reports measurable clinical outcomes such as symptom scores, quality of life measures, or adverse event rates

Exclusion criteria (paper should be EXCLUDED if it):
  - Reviews, editorials, letters, or opinion pieces without original clinical data
  - Studies focused on non-antihistamine allergy treatments (e.g., corticosteroids alone, immunotherapy alone) with no antihistamine arm
  - Animal or in vitro studies without human clinical data
  - Studies using antihistamines solely as pre-medication or adjuncts for non-allergic indications (e.g., anesthesia, chemotherapy-induced nausea)

Now screen the following publication based on its abstract:

Text: the activity of the combination of intravenous docetaxel 75 mg/m2 plus cisplatin 100 mg/m2 administered every 3 weeks for 3 cycles then every 6 weeks was investigated in 51 chemotherapy naive patients with locally advanced or metastatic non-small cell lung cancer (nsclc). the population was 92% male, with a median age of 54 years and median performance status of 1; 80% of patients had metastatic disease, including 37% with bone involvement. all patients received prophylactic premedication (ondansetron, dexamethasone plus cetirizine) and standard hyperhydration. with a median of 4 treatment cycles (range 1-9), 14 of 42 evaluable patients responded (overall response rate 33.3%, 95% ci 19.6-49.6%); the median response duration was 7.3 months, median survival 8.4 months, and 1-year survival rate 35%. the most common adverse event was neutropenia, occurring in two-thirds of patients. neurosensory effects were cumulative but generally mild. no treatment-related deaths occurred. this combination of docetaxel/cisplatin showed activity in advanced nsclc. while it was not clearly superior to single-agent docetaxel, due to differences in prognostic factors among the patients in open trials, a randomised study would be needed to demonstrate definitively whether cisplatin adds to the activity of docetaxel or not.

Provide your step-by-step reasoning, then state your final decision.
```

## chain-of-thought second stage (label-token models)

### system
```
You previously analyzed a publication for a systematic review. Based on your analysis below, state your final screening decision as a single word: INCLUDE or EXCLUDE
```
### user (template)
```
Original screening request:
{first-stage user prompt}

Your analysis:
{first-stage reasoning}

Final decision (single word):
```
