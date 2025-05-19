
import torch
import transformers
import pandas as pd
import random

if torch.cuda.is_available():
    device = torch.device('cuda:4')
else:
    device = 'cpu'

tokenizer = transformers.AutoTokenizer.from_pretrained("/data/vkuttichikeloth/output_llm_sdoh/all_combined/fine") #path to the model file
model = transformers.AutoModelForCausalLM.from_pretrained("/data/vkuttichikeloth/output_llm_sdoh/all_combined/fine") #path to the model file
model = model.to(device)

#D1

# Given a sentence output all SDoH factors that can be inferred from that sentence from the following list: EducationBachelorsOrAbove, LocationRaised, SocialSupportSome, InsuranceNo, PastSmoker, NoFormalEducation, EmploymentOnDisabilityPast, BirthSexMale, MaritalStatusMarried, IsolationYes, LivingAlonePresent, PhysSexAbuseNo, RaceHispanicLatino, InsuranceYes, LivingOtherPresent, LivingOtherPast, MaritalStatusDivorced, EmploymentEmployedPresent, EmploymentOtherPresent, RaceCaucasian, nonSDoH, SexualOrientHomo, LivingHomelessPresent, IsolationNo, MaritalStatusWidowed, AlcoholNo, SexualOrientHetero, MaritalStatusSingle, RaceAfricanAmerican, AdverseChildhoodYes, PhysSexAbuseYes, DrugPast, AlcoholCurrent, EmploymentUnemployedPast, FinancialIssuesYes, SocialSupportStrong, BirthSexFemale, EducationCollege, LivingCareHomePast, MaritalStatusOther, LivingAlonePast, RaceOther, LocationBorn, LivingWithFamilyPast, LivingHomelessPast, SocialSupportNo, EmploymentEmployedPast, LivingWithFamilyPresent, LivingCareHomePresent, DrugNo, EducationHighSchoolOrBelow, AlcoholPast, AdverseChildhoodNo, EmploymentUnemployedPresent, EmploymentOnDisabilityPresent, GenderIdentTransgender, DrugCurrent, Smoker. If the sentence does not mention any SDoH factor then output - nonSDoH.
#UTP
#Given a sentence output all SDoH factors that can be inferred from that sentence from the following list: EmploymentRetiredPresent, LivingAlonePresent, AlcoholCurrent, AlcoholNo, MaritalStatusSingle, RaceHispanicLatino, RaceAfricanAmerican, EmploymentOtherPresent, LivingWithFamilyPresent, EmploymentEmployedPresent, LivingAlonePast, nonSDoH, NonSmoker, RaceAsian, MaritalStatusWidowed, DrugNo, AlcoholPast, EducationHighSchoolOrBelow, PhysActivityRegular, EnvironExposureNo, BirthSexFemale, SocialSupportNo, InsuranceNo, PhysActivityNone, EducationBachelorsOrAbove, EmploymentOnDisabilityPresent, MaritalStatusMarried, SocialSupportStrong, MaritalStatusDivorced, PhysActivityOccasional, EmploymentEmployedPast, BirthSexMale, InsuranceYes, EnvironExposureYes, LocationBorn, LivingCareHomePresent, Smoker, EmploymentUnemployedPresent, RaceCaucasian, EducationCollege, PastSmoker. If the sentence does not mention any SDoH factor then output - nonSDoH.,
#mimic-111
#Given a sentence output all SDoH factors that can be inferred from that sentence from the following list: DrugNo, LocationRaised, EmploymentOtherPresent, EducationCollege, IsolationYes, SocialSupportSome, InsuranceNo, PastSmoker, MaritalStatusWidowed, EmploymentOnDisabilityPresent, SocialSupportStrong, LivingWithFamilyPast, MaritalStatusSingle, LocationBorn, LivingAlonePast, PhysActivityNone, FinancialIssuesNo, LivingAlonePresent, FinancialIssuesYes, SocialSupportNo, EducationBachelorsOrAbove, DrugCurrent, Smoker, SexualOrientBisexual, LivingHomelessPresent, PhysSexAbuseYes, EmploymentEmployedPresent, GenderIdentTransgender, EmploymentRetiredPresent, BirthSexFemale, EducationHighSchoolOrBelow, PhysActivityRegular, BirthSexMale, LivingOtherPresent, EmploymentUnemployedPast, RaceCaucasian, RaceAsian, LivingWithFamilyPresent, AlcoholPast, LivingCareHomePresent, RaceOther, InsuranceYes, LivingOtherPast, AdverseChildhoodYes, MaritalStatusOther, DrugPast, AlcoholNo, RaceAfricanAmerican, MaritalStatusMarried, nonSDoH, LivingHomelessPast, SexualOrientHomo, NonSmoker, FoodInsecurityYes, EmploymentUnemployedPresent, RaceHispanicLatino, LivingCareHomePast, AlcoholCurrent, EmploymentEmployedPast, EmploymentRetiredPast, MaritalStatusDivorced. If the sentence does not mention any SDoH factor then output - nonSDoH.
#mayo
#Given a sentence output all SDoH factors that can be inferred from that sentence from the following list: LivingOtherPresent, LivingHomelessPast, MaritalStatusSingle, IsolationYes, PhysActivityNone, FinancialIssuesYes, SexualOrientHetero, EducationHighSchoolOrBelow, MaritalStatusMarried, EducationBachelorsOrAbove, LivingAlonePresent, PhysActivityRegular, SocialSupportStrong, BirthSexMale, EducationCollege, PhysActivityOccasional, DrugPast, LivingCareHomePresent, InsuranceYes, DrugNo, DrugCurrent, RaceCaucasian, BirthSexFemale, EnvironExposureNo, EmploymentOnDisabilityPresent, NonSmoker, nonSDoH, Smoker, AlcoholCurrent, SocialSupportSome, RaceAsian, PastSmoker, MaritalStatusWidowed, EmploymentUnemployedPresent, GenderIdentCisgender, SocialSupportNo, PhysSexAbuseYes, AlcoholPast, MaritalStatusOther, EmploymentRetiredPresent, AlcoholNo, EmploymentOtherPresent, MaritalStatusDivorced, SexualOrientHomo, EmploymentEmployedPast, LivingWithFamilyPresent, PhysSexAbuseNo, EmploymentEmployedPresent. If the sentence does not mention any SDoH factor then output - nonSDoH

system_prompt = """

### Instruction:
Given a sentence output all SDoH factors that can be inferred from that sentence from the following list along with their values: AdverseChildhood (No, Yes), Alcohol (Current, No, Past), BirthSex (Female, Male), Drug (Current, No, Past), Education (BachelorsOrAbove, College, HighSchoolOrBelow), Employment (EmployedPast, EmployedPresent, OnDisabilityPast, OnDisabilityPresent, OtherPresent, RetiredPast, RetiredPresent, UnemployedPast, UnemployedPresent), EnvironExposure (No, Yes), FinancialIssues (No, Yes), FoodInsecurityYes, GenderIdent (Cisgender, Transgender), Insurance (No, Yes), Isolation (No, Yes), Living (AlonePast, AlonePresent, CareHomePast, CareHomePresent, HomelessPast, HomelessPresent, OtherPast, OtherPresent, WithFamilyPast, WithFamilyPresent), Location (Born, Raised), MaritalStatus (Divorced, Married, Other, Single, Widowed), NoFormalEducation, NonSmoker, PastSmoker, PhysActivity (None, Occasional, Regular), PhysSexAbuse (No, Yes), Race (AfricanAmerican, Asian, Caucasian, HispanicLatino, Other), SexualOrient (Bisexual, Hetero, Homo), Smoker, SocialSupport (No, Some, Strong). If the sentence does not mention any SDoH factor then output - nonSDoH.
"""

wfile = open('/data/vkuttichikeloth/SDoH_llama/results/all_comb/d4_fin.txt', 'w', encoding='utf-8')
wfile.write('TEXT\tGOLD\tPREDICTED_RAW\n')

count = 0

with open('/data/vkuttichikeloth/SDoH_feb2024/data/split_generalization/fine/d4_test.txt', 'r', encoding='utf-8') as f:
    for line in f:
        count += 1
        output = line.strip().split('\t')[1]
        input = line.strip().split('\t')[0]

        proc_input = "\n\n### Input:\n " + input + "\n\n### Response: "

        inputs = tokenizer(system_prompt + proc_input, return_tensors="pt")
        inputs = inputs.to(device)

        generate_ids = model.generate(inputs.input_ids, max_length=2048)
        response = tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]

        answer = response.split('### Response: ')[1]
        answer = answer.replace('\n', ' ')
        print(count)

        #print(response)

        wfile.write(input + '\t' + output + '\t' + answer + '\n')
