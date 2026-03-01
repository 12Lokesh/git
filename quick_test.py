#!/usr/bin/env python3
"""
Quick test for disease data structure
"""

from farming_assistant import DiseaseManagementAdvisor

advisor = DiseaseManagementAdvisor()
result = advisor.diagnose_and_treat('Rice', ['white to gray lesions on leaves'], 28, 85, 150, 60)

print('Disease data structure:')
if result['possible_diseases']:
    disease = result['possible_diseases'][0]
    print(f'Name: {disease["name"]}')
    print(f'Has sprays: {"sprays" in disease}')
    if 'sprays' in disease:
        print(f'Number of sprays: {len(disease["sprays"])}')
        print('Spray details:')
        for spray in disease['sprays']:
            print(f'  - {spray}')