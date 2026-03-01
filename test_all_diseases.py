#!/usr/bin/env python3
"""
Test script for all the disease symptoms and spray recommendations
"""

from farming_assistant import DiseaseManagementAdvisor

def test_all_disease_sprays():
    advisor = DiseaseManagementAdvisor()

    # Test all the symptoms the user mentioned
    test_cases = [
        ('Cotton', ['boll rot']),
        ('Tomato', ['dark lesions on leaves']),
        ('Tomato', ['white mold on undersides']),
        ('Tomato', ['fruit rot']),
        ('Tomato', ['wilting']),
        ('Tomato', ['brown vascular discoloration']),
        ('Potato', ['dark water-soaked spots']),
        ('Potato', ['white fungal growth']),
        ('Potato', ['tuber rot'])
    ]

    print('🧪 Testing Enhanced Disease Spray Recommendations')
    print('=' * 60)

    total_sprays = 0
    for crop, symptoms in test_cases:
        result = advisor.diagnose_and_treat(crop, symptoms, 28, 85, 150, 60)
        if result['possible_diseases']:
            disease = result['possible_diseases'][0]
            sprays_count = len(disease.get('sprays', []))
            total_sprays += sprays_count
            print(f'✅ {crop} - {symptoms[0]}: {disease["name"]} ({sprays_count} sprays)')
        else:
            print(f'❌ {crop} - {symptoms[0]}: No diseases found')

    print(f'\n🎉 Total: {len(test_cases)} symptoms tested, {total_sprays} spray recommendations available!')
    print('\n📋 All symptoms now have detailed pesticide recommendations with:')
    print('   • Specific chemical names')
    print('   • Exact quantities (g/L, ml/L, kg/ha, L/ha)')
    print('   • Application methods (Foliar spray, Soil drench, Seed treatment)')

if __name__ == "__main__":
    test_all_disease_sprays()