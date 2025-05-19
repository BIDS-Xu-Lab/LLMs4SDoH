
import torch
import transformers
import pandas as pd
import random

if torch.cuda.is_available():
    device = torch.device('cuda:5')
else:
    device = 'cpu'

tokenizer = transformers.AutoTokenizer.from_pretrained("/data/vkuttichikeloth/output_llm_sdoh/all_combined/coarse") #path to the model file
model = transformers.AutoModelForCausalLM.from_pretrained("/data/vkuttichikeloth/output_llm_sdoh/all_combined/coarse") #path to the model file
model = model.to(device)

#HCPC
# "instruction": "Given a sentence output all SDoH factors that can be inferred from that sentence from the following list: AdverseChildhood, Alcohol, Drug, BirthSex, EducationLevel, EmploymentStatus, FinancialIssues, GenderIdentity, Insurance, Isolation, LivingStatus, LocationBornRaised, MaritalStatus, PhysSexAbuse, Race, SexualOrientation, SocialSupport and Smoking. If the sentence does not mention any SDoH factor then output - nonSDoH.",
#UTP
# "instruction": "Given a sentence output all SDoH factors that can be inferred from that sentence from the following list: Alcohol, BirthSex, Drug, EducationLevel, EmploymentStatus, EnvironExposure, Insurance, LivingStatus, LocationBornRaised, MaritalStatus, PhysicalActivity, Race, Smoking and SocialSupport. If the sentence does not mention any SDoH factor then output - nonSDoH.",
#mimic iii
# "instruction": "Given a sentence output all SDoH factors that can be inferred from that sentence from the following list: AdverseChildhood, Alcohol, BirthSex, Drug, EducationLevel, EmploymentStatus, FinancialIssues, FoodInsecurity, GenderIdentity, Insurance, Isolation, LivingStatus, LocationBornRaised, MaritalStatus, PhysicalActivity, PhysSexAbuse, Race, Smoking, SocialSupport and SexualOrientation. If the sentence does not mention any SDoH factor then output - nonSDoH.",
#mayo
# "instruction": "Given a sentence output all SDoH factors that can be inferred from that sentence from the following list: Alcohol, BirthSex, Drug, EducationLevel, EmploymentStatus, EnvironExposure, FinancialIssues, GenderIdentity, Insurance, Isolation, LivingStatus, MaritalStatus, PhysicalActivity, PhysSexAbuse, Race, SexualOrientation, Smoking, and SocialSupport. If the sentence does not mention any SDoH factor then output - nonSDoH.",
 
# all
# "instruction": "Given a sentence output all SDoH factors that can be inferred from that sentence from the following list: AdverseChildhood, Alcohol, BirthSex, Drug, EducationLevel, EmploymentStatus, EnvironExposure, FinancialIssues, FoodInsecurity, GenderIdentity, Insurance, Isolation, LivingStatus, LocationBornRaised, MaritalStatus, PhysicalActivity, PhysSexAbuse, Race, SexualOrientation, Smoking, and SocialSupport. If the sentence does not mention any SDoH factor then output - nonSDoH.",


system_prompt = """

### Instruction:
Given a sentence output all SDoH factors that can be inferred from that sentence from the following list: AdverseChildhood, Alcohol, BirthSex, Drug, EducationLevel, EmploymentStatus, EnvironExposure, FinancialIssues, FoodInsecurity, GenderIdentity, Insurance, Isolation, LivingStatus, LocationBornRaised, MaritalStatus, PhysicalActivity, PhysSexAbuse, Race, SexualOrientation, Smoking, and SocialSupport. If the sentence does not mention any SDoH factor then output - nonSDoH.
"""

wfile = open('/data/vkuttichikeloth/SDoH_llama/results/all_comb/d4_cor.txt', 'w', encoding='utf-8')
wfile.write('TEXT\tGOLD\tPREDICTED_RAW\n')

count = 0

with open('/data/vkuttichikeloth/SDoH_feb2024/data/split_generalization/course/d4_test.txt', 'r', encoding='utf-8') as f:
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
