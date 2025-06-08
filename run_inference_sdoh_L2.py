
import torch
import transformers
import pandas as pd
import random

if torch.cuda.is_available():
    device = torch.device('cuda:4') #replace cuda device
else:
    device = 'cpu'

tokenizer = transformers.AutoTokenizer.from_pretrained("/path/to/finetuned/model") #replace path to the finetuned model
model = transformers.AutoModelForCausalLM.from_pretrained("/path/to/finetuned/model") #replace path to the finetuned model
model = model.to(device)


system_prompt = """

### Instruction:
Given a sentence output all SDoH factors that can be inferred from that sentence 
from the following list along with their values: AdverseChildhood (No, Yes), Alcohol (Current, No, Past), 
BirthSex (Female, Male), Drug (Current, No, Past), Education (BachelorsOrAbove, College, HighSchoolOrBelow), 
Employment (EmployedPast, EmployedPresent, OnDisabilityPast, OnDisabilityPresent, OtherPresent, RetiredPast, 
RetiredPresent, UnemployedPast, UnemployedPresent), EnvironExposure (No, Yes), FinancialIssues (No, Yes), 
FoodInsecurityYes, GenderIdent (Cisgender, Transgender), Insurance (No, Yes), Isolation (No, Yes), 
Living (AlonePast, AlonePresent, CareHomePast, CareHomePresent, HomelessPast, 
HomelessPresent, OtherPast, OtherPresent, WithFamilyPast, WithFamilyPresent), 
Location (Born, Raised), MaritalStatus (Divorced, Married, Other, Single, Widowed), 
NoFormalEducation, NonSmoker, PastSmoker, PhysActivity (None, Occasional, Regular), 
PhysSexAbuse (No, Yes), Race (AfricanAmerican, Asian, Caucasian, HispanicLatino, Other), 
SexualOrient (Bisexual, Hetero, Homo), Smoker, SocialSupport (No, Some, Strong). 
If the sentence does not mention any SDoH factor then output - nonSDoH.
"""

wfile = open('/path/to/model/predictions.txt', 'w', encoding='utf-8') #replace with path to model output predictions
wfile.write('TEXT\tGOLD\tPREDICTED_RAW\n')

count = 0

with open('/path/to/input/file.txt', 'r', encoding='utf-8') as f: #replace with path of the input file with sentences you want to predict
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
