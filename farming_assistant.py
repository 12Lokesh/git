"""
AI-Powered Personal Farming Assistant
A complete intelligent farming system with multiple ML-powered modules
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import warnings
warnings.filterwarnings('ignore')

# =====================================================
# 1. CROP RECOMMENDATION SYSTEM
# =====================================================

class CropRecommendationSystem:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.crop_names = ['Rice', 'Wheat', 'Cotton', 'Maize', 'Sugarcane', 
                          'Pulses', 'Groundnut', 'Potato', 'Tomato', 'Onion']
        
    def create_sample_data(self):
        """Create sample training data"""
        np.random.seed(42)
        n_samples = 1000
        
        data = {
            'N': np.random.randint(0, 140, n_samples),
            'P': np.random.randint(5, 145, n_samples),
            'K': np.random.randint(5, 205, n_samples),
            'temperature': np.random.uniform(8, 45, n_samples),
            'humidity': np.random.uniform(14, 100, n_samples),
            'ph': np.random.uniform(3.5, 9.5, n_samples),
            'rainfall': np.random.uniform(20, 300, n_samples)
        }
        
        df = pd.DataFrame(data)
        
        # Create crop labels based on conditions
        crops = []
        for _, row in df.iterrows():
            if row['rainfall'] > 200 and row['humidity'] > 80:
                crops.append('Rice')
            elif row['temperature'] < 25 and row['rainfall'] < 100:
                crops.append('Wheat')
            elif row['temperature'] > 30 and row['N'] > 80:
                crops.append('Cotton')
            elif row['K'] > 150 and row['temperature'] > 25:
                crops.append('Maize')
            elif row['rainfall'] > 150 and row['N'] > 100:
                crops.append('Sugarcane')
            elif row['ph'] > 6 and row['P'] > 60:
                crops.append('Pulses')
            elif row['K'] > 100 and row['temperature'] > 28:
                crops.append('Groundnut')
            elif row['ph'] < 7 and row['N'] > 70:
                crops.append('Potato')
            elif row['temperature'] > 20 and row['P'] > 80:
                crops.append('Tomato')
            else:
                crops.append('Onion')
        
        df['crop'] = crops
        return df
    
    def train_model(self):
        """Train the crop recommendation model"""
        print("🌱 Training Crop Recommendation Model...")
        df = self.create_sample_data()
        
        X = df[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']]
        y = df['crop']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.model.fit(X_train_scaled, y_train)
        
        accuracy = self.model.score(X_test_scaled, y_test)
        print(f"✅ Model trained successfully! Accuracy: {accuracy*100:.2f}%\n")
        
    def recommend_crop(self, N, P, K, temperature, humidity, ph, rainfall):
        """Recommend best crop based on parameters"""
        if self.model is None:
            self.train_model()
        
        input_data = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
        input_scaled = self.scaler.transform(input_data)
        
        prediction = self.model.predict(input_scaled)[0]
        probabilities = self.model.predict_proba(input_scaled)[0]
        confidence = max(probabilities) * 100
        
        return prediction, confidence


# =====================================================
# 2. SOIL HEALTH ANALYZER
# =====================================================

class SoilHealthAnalyzer:
    def analyze_soil(self, N, P, K, ph):
        """Analyze soil health and provide recommendations"""
        # Analyze each nutrient
        n_status = self._analyze_nutrient(N, 'Nitrogen (N)', 40, 80)
        p_status = self._analyze_nutrient(P, 'Phosphorus (P)', 30, 60)
        k_status = self._analyze_nutrient(K, 'Potassium (K)', 40, 80)
        ph_status = self._analyze_ph(ph)
        
        # Overall soil health score
        scores = [n_status[1], p_status[1], k_status[1], ph_status[1]]
        overall_score = sum(scores) / len(scores)
        
        # Fertilizer recommendations
        recommendations = []
        
        if N < 40:
            recommendations.append("• Urea (46-0-0) - 50 kg/hectare")
            recommendations.append("• Ammonium Nitrate (34-0-0) - 60 kg/hectare")
        
        if P < 30:
            recommendations.append("• Single Super Phosphate (0-16-0) - 40 kg/hectare")
            recommendations.append("• DAP (18-46-0) - 30 kg/hectare")
        
        if K < 40:
            recommendations.append("• Muriate of Potash (0-0-60) - 35 kg/hectare")
        
        if not recommendations:
            recommendations.append("✅ No additional fertilizer needed - soil is well balanced!")
        
        # Determine status
        if overall_score >= 80:
            status = "EXCELLENT - Soil is in great condition!"
        elif overall_score >= 60:
            status = "GOOD - Minor improvements needed"
        elif overall_score >= 40:
            status = "MODERATE - Significant improvements needed"
        else:
            status = "POOR - Urgent action required"
        
        return {
            'score': overall_score,
            'status': status,
            'n_status': n_status[0],
            'p_status': p_status[0],
            'k_status': k_status[0],
            'ph_status': ph_status[0],
            'recommendations': recommendations
        }
    
    def _analyze_nutrient(self, value, name, low_thresh, high_thresh):
        """Analyze individual nutrient"""
        if value < low_thresh:
            status = f"LOW - Add {name} fertilizers"
            score = (value / low_thresh) * 50
        elif value > high_thresh:
            status = f"HIGH - Reduce {name} input"
            score = 75
        else:
            status = "OPTIMAL"
            score = 100
        
        return status, score
    
    def _analyze_ph(self, ph):
        """Analyze soil pH"""
        if ph < 6.0:
            status = "ACIDIC - Add lime to increase pH"
            score = 60
        elif ph > 7.5:
            status = "ALKALINE - Add sulfur to decrease pH"
            score = 60
        else:
            status = "OPTIMAL for most crops"
            score = 100
        
        return status, score
    
    def _recommend_fertilizer(self, N, P, K):
        """Recommend specific fertilizers"""
        recommendations = []
        
        if N < 40:
            recommendations.append("• Urea (46-0-0) - 50 kg/hectare")
            recommendations.append("• Ammonium Nitrate (34-0-0) - 60 kg/hectare")
        
        if P < 30:
            recommendations.append("• Single Super Phosphate (0-16-0) - 40 kg/hectare")
            recommendations.append("• DAP (18-46-0) - 30 kg/hectare")
        
        if K < 40:
            recommendations.append("• Muriate of Potash (0-0-60) - 35 kg/hectare")
        
        if not recommendations:
            print("✅ No additional fertilizer needed - soil is well balanced!")
        else:
            for rec in recommendations:
                print(rec)


# =====================================================
# 3. SMART IRRIGATION ADVISOR
# =====================================================

class SmartIrrigationAdvisor:
    def calculate_water_requirement(self, crop, area_hectares, temperature, humidity, rainfall, soil_moisture):
        """Calculate water requirement for irrigation"""
        # Crop water requirements (mm/day)
        crop_water_needs = {
            'Rice': 7.5,
            'Wheat': 4.5,
            'Cotton': 5.5,
            'Maize': 5.0,
            'Sugarcane': 8.0,
            'Pulses': 3.5,
            'Groundnut': 4.0,
            'Potato': 5.0,
            'Tomato': 6.0,
            'Onion': 4.5
        }
        
        base_requirement = crop_water_needs.get(crop, 5.0)
        
        # Adjust for temperature
        if temperature > 35:
            temp_factor = 1.3
        elif temperature > 30:
            temp_factor = 1.15
        elif temperature < 20:
            temp_factor = 0.85
        else:
            temp_factor = 1.0
        
        # Adjust for humidity
        if humidity < 40:
            humidity_factor = 1.2
        elif humidity > 80:
            humidity_factor = 0.8
        else:
            humidity_factor = 1.0
        
        # Calculate effective rainfall
        effective_rainfall = rainfall * 0.8  # 80% efficiency
        
        # Calculate water need
        daily_water_need = base_requirement * temp_factor * humidity_factor
        
        # Adjust for soil moisture
        if soil_moisture < 30:
            moisture_adjustment = 1.3
            urgency = "URGENT"
        elif soil_moisture < 50:
            moisture_adjustment = 1.1
            urgency = "MODERATE"
        else:
            moisture_adjustment = 0.8
            urgency = "LOW"
        
        final_water_need = max(0, (daily_water_need * moisture_adjustment - effective_rainfall))
        total_water = final_water_need * area_hectares * 10  # Convert to cubic meters
        
        # Irrigation schedule
        if urgency == "URGENT":
            schedule = "🔴 Irrigate immediately - within next 6 hours\n   Duration: 4-6 hours"
        elif urgency == "MODERATE":
            schedule = "🟡 Irrigate within 24 hours\n   Duration: 3-4 hours"
        else:
            schedule = "🟢 No immediate irrigation needed\n   Next irrigation: 2-3 days"
        
        return {
            'crop': crop,
            'area': area_hectares,
            'base_requirement': base_requirement,
            'soil_moisture': soil_moisture,
            'rainfall': rainfall,
            'daily_water_need': final_water_need,
            'total_water': total_water,
            'urgency': urgency,
            'schedule': schedule
        }


# =====================================================
# 4. WEATHER-BASED ADVISORY SYSTEM
# =====================================================

class WeatherAdvisory:
    def provide_advisory(self, temperature, humidity, rainfall, wind_speed):
        """Provide farming advisory based on weather"""
        advisories = []
        
        # Temperature-based
        if temperature > 40:
            advisories.append("🌡️  HEAT ALERT: Provide shade for crops, increase irrigation")
        elif temperature > 35:
            advisories.append("☀️  High temperature: Monitor crops for heat stress")
        elif temperature < 10:
            advisories.append("❄️  FROST WARNING: Cover sensitive crops")
        
        # Humidity-based
        if humidity > 85:
            advisories.append("💧 High humidity: Risk of fungal diseases - apply fungicide")
        elif humidity < 30:
            advisories.append("🏜️  Low humidity: Increase irrigation frequency")
        
        # Rainfall-based
        if rainfall > 50:
            advisories.append("🌧️  HEAVY RAIN: Delay irrigation, check drainage")
        elif rainfall > 20:
            advisories.append("🌦️  Moderate rain: Reduce irrigation accordingly")
        elif rainfall == 0 and humidity < 50:
            advisories.append("☀️  No rain: Ensure adequate irrigation")
        
        # Wind-based
        if wind_speed > 40:
            advisories.append("💨 STRONG WIND: Delay spraying, secure structures")
        elif wind_speed > 25:
            advisories.append("🌬️  Moderate wind: Be cautious with pesticide application")
        
        # General advice
        if temperature > 30 and humidity < 40:
            advisories.append("⚠️  Hot & Dry: High evaporation - increase water supply")
        
        if not advisories:
            advisories.append("✅ Weather conditions are favorable for farming")
        
        return {
            'temperature': temperature,
            'humidity': humidity,
            'rainfall': rainfall,
            'wind_speed': wind_speed,
            'advisories': advisories
        }


# =====================================================
# 5. YIELD PREDICTION SYSTEM
# =====================================================

class YieldPredictor:
    def predict_yield(self, crop, area, N, P, K, rainfall, temperature):
        """Predict crop yield based on parameters"""
        print("\n📈 CROP YIELD PREDICTION")
        print("=" * 50)
        
        # Base yields (tons/hectare)
        base_yields = {
            'Rice': 4.5,
            'Wheat': 3.8,
            'Cotton': 2.5,
            'Maize': 5.2,
            'Sugarcane': 70.0,
            'Pulses': 2.0,
            'Groundnut': 2.8,
            'Potato': 25.0,
            'Tomato': 40.0,
            'Onion': 20.0
        }
        
        base_yield = base_yields.get(crop, 3.0)
        
        # Nutrient factor
        optimal_n = 80
        optimal_p = 50
        optimal_k = 60
        
        n_factor = min(N / optimal_n, 1.2)
        p_factor = min(P / optimal_p, 1.2)
        k_factor = min(K / optimal_k, 1.2)
        nutrient_factor = (n_factor + p_factor + k_factor) / 3
        
        # Weather factor
        if 150 < rainfall < 250 and 20 < temperature < 30:
            weather_factor = 1.1
        elif rainfall < 50 or temperature > 40:
            weather_factor = 0.7
        else:
            weather_factor = 0.9
        
        # Calculate predicted yield
        predicted_yield_per_hectare = base_yield * nutrient_factor * weather_factor
        total_yield = predicted_yield_per_hectare * area
        
        print(f"Crop: {crop}")
        print(f"Area: {area} hectares")
        print(f"Nutrient Factor: {nutrient_factor:.2f}")
        print(f"Weather Factor: {weather_factor:.2f}")
        print(f"\n🎯 Predicted Yield: {predicted_yield_per_hectare:.2f} tons/hectare")
        print(f"🎯 Total Production: {total_yield:.2f} tons")
        
        # Quality assessment
        if nutrient_factor > 1.0 and weather_factor > 1.0:
            quality = "EXCELLENT"
        elif nutrient_factor > 0.8 and weather_factor > 0.8:
            quality = "GOOD"
        else:
            quality = "MODERATE"
        
        print(f"📊 Expected Quality: {quality}")
        
        return predicted_yield_per_hectare, total_yield


# =====================================================
# 6. FERTILIZER SPRAYING ADVISOR
# =====================================================

class FertilizerSprayingAdvisor:
    def get_spraying_schedule(self, crop, growth_stage, temperature, humidity, rainfall, soil_moisture, wind_speed=None):
        """Provide optimal timing and methods for fertilizer application"""
        
        # Crop-specific fertilizer schedules
        crop_schedules = {
            'Rice': {
                'Basal': 'Apply at sowing/transplanting',
                'Tillering': '21-25 days after transplanting',
                'Panicle_Initiation': '45-50 days after transplanting',
                'Flowering': '60-65 days after transplanting'
            },
            'Wheat': {
                'Basal': 'Apply at sowing',
                'Crown_Root_Initiation': '20-25 days after sowing',
                'Tillering': '35-40 days after sowing',
                'Jointing': '50-55 days after sowing'
            },
            'Cotton': {
                'Basal': 'Apply at sowing',
                'Square_Formation': '30-35 days after sowing',
                'Flowering': '50-60 days after sowing',
                'Boll_Formation': '70-80 days after sowing'
            },
            'Maize': {
                'Basal': 'Apply at sowing',
                'Knee_High': '25-30 days after sowing',
                'Tasseling': '45-50 days after sowing',
                'Silking': '55-60 days after sowing'
            },
            'Sugarcane': {
                'Basal': 'Apply at planting',
                'Tillering': '45-60 days after planting',
                'Grand_Growth': '90-120 days after planting',
                'Maturity': '180-240 days after planting'
            },
            'Potato': {
                'Basal': 'Apply at planting',
                'Tuber_Initiation': '25-30 days after planting',
                'Tuber_Bulking': '40-50 days after planting'
            },
            'Tomato': {
                'Basal': 'Apply at transplanting',
                'Flowering': '30-35 days after transplanting',
                'Fruit_Set': '45-50 days after transplanting',
                'Fruit_Development': '60-70 days after transplanting'
            }
        }
        
        # Get crop schedule
        schedule = crop_schedules.get(crop, {
            'Basal': 'Apply at planting/sowing',
            'Early_Growth': '2-3 weeks after planting',
            'Mid_Growth': '4-6 weeks after planting',
            'Late_Growth': '6-8 weeks after planting'
        })
        
        # Weather-based timing adjustments
        weather_factors = []
        
        if rainfall > 20:
            weather_factors.append("⚠️  Delay spraying for 2-3 days after heavy rain")
        
        if temperature > 35:
            weather_factors.append("🌡️ Avoid spraying during peak heat (10 AM - 4 PM)")
        
        if humidity > 80:
            weather_factors.append("💧 High humidity - use water-based fertilizers")
        
        if wind_speed and wind_speed > 15:
            weather_factors.append("💨 Avoid spraying in windy conditions (>15 km/h)")
        
        # Best spraying times
        best_times = []
        if temperature < 30 and humidity < 70:
            best_times.append("🌅 Early morning (6-9 AM) or evening (5-7 PM)")
        else:
            best_times.append("🌅 Early morning (6-8 AM) when temperature is cooler")
        
        # Fertilizer application methods
        methods = {
            'Foliar_Spray': 'Dilute fertilizer in water and spray on leaves',
            'Soil_Application': 'Mix with soil or apply around root zone',
            'Drip_Irrigation': 'Inject through irrigation system',
            'Broadcasting': 'Spread evenly across field'
        }
        
        # Current recommendations based on growth stage
        current_stage = growth_stage if growth_stage in schedule else list(schedule.keys())[0]
        timing = schedule[current_stage]
        
        recommendations = [
            f"📅 Current Stage ({current_stage}): Apply fertilizers {timing}",
            f"🌡️ Best spraying time: {best_times[0]}",
            f"💧 Application method: {methods['Foliar_Spray']} for quick absorption",
            f"🔄 Frequency: Every 2-3 weeks during active growth period"
        ]
        
        if weather_factors:
            recommendations.extend(weather_factors)
        
        return {
            'crop': crop,
            'current_stage': current_stage,
            'timing': timing,
            'best_spraying_times': best_times,
            'weather_considerations': weather_factors,
            'application_methods': methods,
            'recommendations': recommendations
        }


# =====================================================
# 7. DISEASE MANAGEMENT ADVISOR
# =====================================================

class DiseaseManagementAdvisor:
    def diagnose_and_treat(self, crop, symptoms, temperature, humidity, rainfall, soil_moisture):
        """Diagnose crop diseases and provide treatment recommendations"""
        
        # Common crop diseases and their symptoms
        disease_database = {
            'Rice': {
                'Blast': {
                    'symptoms': ['white to gray lesions on leaves', 'diamond-shaped spots', 'neck blast'],
                    'conditions': {'temperature': (25, 32), 'humidity': (80, 100), 'rainfall': (10, 50)},
                    'treatment': [
                        '🧪 **Primary Spray**: Tricyclazole 75% WP @ 0.6g/L water (600g/ha)',
                        '🧪 **Alternative**: Carbendazim 50% WP @ 1g/L water (1kg/ha)',
                        '⏰ **Timing**: Apply at first symptom appearance, repeat every 10-14 days',
                        '💧 **Application**: Spray thoroughly on both sides of leaves',
                        '🔄 **Frequency**: 2-3 applications per season',
                        '⚠️ **PHI**: 14 days before harvest'
                    ],
                    'sprays': [
                        {'name': 'Tricyclazole 75% WP', 'quantity': '0.6g/L', 'per_hectare': '600g/ha', 'method': 'Foliar spray'},
                        {'name': 'Carbendazim 50% WP', 'quantity': '1g/L', 'per_hectare': '1kg/ha', 'method': 'Foliar spray'},
                        {'name': 'Validamycin 3% L', 'quantity': '2ml/L', 'per_hectare': '2L/ha', 'method': 'Foliar spray'}
                    ]
                },
                'Bacterial_Blight': {
                    'symptoms': ['water-soaked lesions', 'yellow halos', 'leaf wilting'],
                    'conditions': {'temperature': (25, 30), 'humidity': (70, 90), 'rainfall': (15, 40)},
                    'treatment': [
                        '🧪 **Primary Spray**: Copper Oxychloride 50% WP @ 3g/L water (3kg/ha)',
                        '🧪 **Alternative**: Streptomycin Sulphate 90% SP @ 0.5g/L water (500g/ha)',
                        '⏰ **Timing**: Apply at seedling stage, repeat every 10-15 days',
                        '💧 **Application**: Spray on leaves and sheath',
                        '🔄 **Frequency**: 3-4 applications per season',
                        '⚠️ **PHI**: 7 days before harvest'
                    ],
                    'sprays': [
                        {'name': 'Copper Oxychloride 50% WP', 'quantity': '3g/L', 'per_hectare': '3kg/ha', 'method': 'Foliar spray'},
                        {'name': 'Streptomycin Sulphate 90% SP', 'quantity': '0.5g/L', 'per_hectare': '500g/ha', 'method': 'Foliar spray'},
                        {'name': 'Plantomycin 10% WP', 'quantity': '1g/L', 'per_hectare': '1kg/ha', 'method': 'Foliar spray'}
                    ]
                }
            },
            'Wheat': {
                'Rust': {
                    'symptoms': ['orange to reddish-brown pustules', 'yellowing leaves'],
                    'conditions': {'temperature': (15, 25), 'humidity': (60, 80), 'rainfall': (5, 20)},
                    'treatment': [
                        '🧪 **Primary Spray**: Propiconazole 25% EC @ 1ml/L water (1L/ha)',
                        '🧪 **Alternative**: Hexaconazole 5% EC @ 2ml/L water (2L/ha)',
                        '⏰ **Timing**: Apply at flag leaf emergence, repeat if needed',
                        '💧 **Application**: Thorough coverage of leaves and stems',
                        '🔄 **Frequency**: 1-2 applications per season',
                        '⚠️ **PHI**: 30 days before harvest'
                    ],
                    'sprays': [
                        {'name': 'Propiconazole 25% EC', 'quantity': '1ml/L', 'per_hectare': '1L/ha', 'method': 'Foliar spray'},
                        {'name': 'Hexaconazole 5% EC', 'quantity': '2ml/L', 'per_hectare': '2L/ha', 'method': 'Foliar spray'},
                        {'name': 'Tebuconazole 25.9% EC', 'quantity': '1ml/L', 'per_hectare': '1L/ha', 'method': 'Foliar spray'}
                    ]
                },
                'Powdery_Mildew': {
                    'symptoms': ['white powdery coating', 'leaf curling', 'stunted growth'],
                    'conditions': {'temperature': (20, 25), 'humidity': (40, 70), 'rainfall': (0, 10)},
                    'treatment': [
                        '🧪 **Primary Spray**: Sulphur 80% WDG @ 2g/L water (2kg/ha)',
                        '🧪 **Alternative**: Karathane 40% EC @ 1ml/L water (1L/ha)',
                        '⏰ **Timing**: Apply at first sign of disease, repeat every 10-15 days',
                        '💧 **Application**: Spray on both leaf surfaces',
                        '🔄 **Frequency**: 2-3 applications per season',
                        '⚠️ **PHI**: 15 days before harvest'
                    ],
                    'sprays': [
                        {'name': 'Sulphur 80% WDG', 'quantity': '2g/L', 'per_hectare': '2kg/ha', 'method': 'Foliar spray'},
                        {'name': 'Karathane 40% EC', 'quantity': '1ml/L', 'per_hectare': '1L/ha', 'method': 'Foliar spray'},
                        {'name': 'Dinocap 48% EC', 'quantity': '2ml/L', 'per_hectare': '2L/ha', 'method': 'Foliar spray'}
                    ]
                }
            },
            'Cotton': {
                'Bacterial_Blight': {
                    'symptoms': ['angular leaf spots', 'dark lesions', 'boll rot'],
                    'conditions': {'temperature': (28, 35), 'humidity': (70, 90), 'rainfall': (10, 30)},
                    'treatment': [
                        '🧪 **Primary Spray**: Streptocycline 90% SP @ 1g/L water (1kg/ha)',
                        '🧪 **Alternative**: Copper Oxychloride 50% WP @ 3g/L water (3kg/ha)',
                        '⏰ **Timing**: Apply at square formation, repeat every 10-15 days',
                        '💧 **Application**: Spray on leaves, squares, and bolls',
                        '🔄 **Frequency**: 3-4 applications per season',
                        '⚠️ **PHI**: 10 days before harvest'
                    ],
                    'sprays': [
                        {'name': 'Streptocycline 90% SP', 'quantity': '1g/L', 'per_hectare': '1kg/ha', 'method': 'Foliar spray'},
                        {'name': 'Copper Oxychloride 50% WP', 'quantity': '3g/L', 'per_hectare': '3kg/ha', 'method': 'Foliar spray'},
                        {'name': 'Plantomycin 10% WP', 'quantity': '1g/L', 'per_hectare': '1kg/ha', 'method': 'Foliar spray'}
                    ]
                },
                'Boll_Rot': {
                    'symptoms': ['boll rot', 'dark lesions on bolls', 'rotting bolls', 'premature boll opening'],
                    'conditions': {'temperature': (30, 40), 'humidity': (80, 95), 'rainfall': (15, 35)},
                    'treatment': [
                        '🧪 **Primary Spray**: Carbendazim 50% WP @ 1g/L water (1kg/ha)',
                        '🧪 **Alternative**: Mancozeb 75% WP @ 2g/L water (2kg/ha)',
                        '🧪 **Fungicide Mix**: Carbendazim + Copper Oxychloride @ 0.5g/L + 1.5g/L water (750g/ha + 1.5kg/ha)',
                        '⏰ **Timing**: Apply at boll formation stage, repeat every 10-12 days',
                        '💧 **Application**: Thorough coverage of bolls and surrounding areas',
                        '🔄 **Frequency**: 3-4 applications during boll development',
                        '⚠️ **PHI**: 15 days before harvest'
                    ],
                    'sprays': [
                        {'name': 'Carbendazim 50% WP', 'quantity': '1g/L', 'per_hectare': '1kg/ha', 'method': 'Foliar spray'},
                        {'name': 'Mancozeb 75% WP', 'quantity': '2g/L', 'per_hectare': '2kg/ha', 'method': 'Foliar spray'},
                        {'name': 'Thiophanate Methyl 70% WP', 'quantity': '1g/L', 'per_hectare': '1kg/ha', 'method': 'Foliar spray'},
                        {'name': 'Copper Oxychloride 50% WP', 'quantity': '3g/L', 'per_hectare': '3kg/ha', 'method': 'Foliar spray'}
                    ]
                }
            },
            'Tomato': {
                'Late_Blight': {
                    'symptoms': ['dark lesions on leaves', 'white mold on undersides', 'fruit rot'],
                    'conditions': {'temperature': (15, 25), 'humidity': (85, 100), 'rainfall': (20, 50)},
                    'treatment': [
                        '🧪 **Primary Spray**: Mancozeb 75% WP @ 2g/L water (2kg/ha)',
                        '🧪 **Alternative**: Chlorothalonil 75% WP @ 2g/L water (2kg/ha)',
                        '🧪 **Systemic**: Metalaxyl 8% + Mancozeb 64% WP @ 2g/L water (2kg/ha)',
                        '⏰ **Timing**: Apply at first symptom, repeat every 7-10 days',
                        '💧 **Application**: Spray on leaves, stems, and fruits',
                        '🔄 **Frequency**: 4-6 applications per season',
                        '⚠️ **PHI**: 5 days before harvest'
                    ],
                    'sprays': [
                        {'name': 'Mancozeb 75% WP', 'quantity': '2g/L', 'per_hectare': '2kg/ha', 'method': 'Foliar spray'},
                        {'name': 'Chlorothalonil 75% WP', 'quantity': '2g/L', 'per_hectare': '2kg/ha', 'method': 'Foliar spray'},
                        {'name': 'Metalaxyl 8% + Mancozeb 64% WP', 'quantity': '2g/L', 'per_hectare': '2kg/ha', 'method': 'Foliar spray'},
                        {'name': 'Copper Oxychloride 50% WP', 'quantity': '3g/L', 'per_hectare': '3kg/ha', 'method': 'Foliar spray'}
                    ]
                },
                'Fusarium_Wilt': {
                    'symptoms': ['yellowing leaves', 'wilting', 'brown vascular discoloration'],
                    'conditions': {'temperature': (24, 32), 'humidity': (60, 80), 'soil_moisture': (30, 60)},
                    'treatment': [
                        '🧪 **Soil Treatment**: Carbendazim 50% WP @ 1g/L water (1kg/ha) as drench',
                        '🧪 **Foliar Spray**: Validamycin 3% L @ 2ml/L water (2L/ha)',
                        '🧪 **Preventive**: Trichoderma viride @ 10g/kg seed treatment',
                        '⏰ **Timing**: Apply at transplanting and repeat monthly',
                        '💧 **Application**: Soil drench followed by foliar spray',
                        '🔄 **Frequency**: 3-4 applications per season',
                        '⚠️ **PHI**: 7 days before harvest'
                    ],
                    'sprays': [
                        {'name': 'Carbendazim 50% WP', 'quantity': '1g/L', 'per_hectare': '1kg/ha', 'method': 'Soil drench'},
                        {'name': 'Validamycin 3% L', 'quantity': '2ml/L', 'per_hectare': '2L/ha', 'method': 'Foliar spray'},
                        {'name': 'Thiophanate Methyl 70% WP', 'quantity': '1g/L', 'per_hectare': '1kg/ha', 'method': 'Foliar spray'},
                        {'name': 'Trichoderma viride', 'quantity': '10g/kg', 'per_hectare': 'N/A', 'method': 'Seed treatment'}
                    ]
                },
                'Fruit_Rot': {
                    'symptoms': ['fruit rot', 'dark spots on fruits', 'soft rotting fruits', 'fruit drop'],
                    'conditions': {'temperature': (20, 30), 'humidity': (75, 95), 'rainfall': (15, 35)},
                    'treatment': [
                        '🧪 **Primary Spray**: Carbendazim 50% WP @ 1g/L water (1kg/ha)',
                        '🧪 **Alternative**: Mancozeb 75% WP @ 2g/L water (2kg/ha)',
                        '🧪 **Combination**: Carbendazim + Mancozeb @ 0.5g/L + 1g/L water (500g/ha + 1kg/ha)',
                        '⏰ **Timing**: Apply at fruit setting, repeat every 10-12 days',
                        '💧 **Application**: Thorough coverage of fruits and calyx',
                        '🔄 **Frequency**: 3-4 applications during fruit development',
                        '⚠️ **PHI**: 7 days before harvest'
                    ],
                    'sprays': [
                        {'name': 'Carbendazim 50% WP', 'quantity': '1g/L', 'per_hectare': '1kg/ha', 'method': 'Foliar spray'},
                        {'name': 'Mancozeb 75% WP', 'quantity': '2g/L', 'per_hectare': '2kg/ha', 'method': 'Foliar spray'},
                        {'name': 'Thiophanate Methyl 70% WP', 'quantity': '1g/L', 'per_hectare': '1kg/ha', 'method': 'Foliar spray'},
                        {'name': 'Copper Oxychloride 50% WP', 'quantity': '3g/L', 'per_hectare': '3kg/ha', 'method': 'Foliar spray'}
                    ]
                }
            },
            'Potato': {
                'Late_Blight': {
                    'symptoms': ['dark water-soaked spots', 'white fungal growth', 'tuber rot'],
                    'conditions': {'temperature': (10, 25), 'humidity': (85, 100), 'rainfall': (15, 40)},
                    'treatment': [
                        '🧪 **Primary Spray**: Chlorothalonil 75% WP @ 2g/L water (2kg/ha)',
                        '🧪 **Alternative**: Mancozeb 75% WP @ 2g/L water (2kg/ha)',
                        '🧪 **Systemic**: Metalaxyl 8% + Mancozeb 64% WP @ 2g/L water (2kg/ha)',
                        '🧪 **Protectant**: Copper Oxychloride 50% WP @ 3g/L water (3kg/ha)',
                        '⏰ **Timing**: Apply at 4-6 week intervals starting from emergence',
                        '💧 **Application**: Spray on foliage, avoid tubers',
                        '🔄 **Frequency**: 4-6 applications per season',
                        '⚠️ **PHI**: 7 days before harvest'
                    ],
                    'sprays': [
                        {'name': 'Chlorothalonil 75% WP', 'quantity': '2g/L', 'per_hectare': '2kg/ha', 'method': 'Foliar spray'},
                        {'name': 'Mancozeb 75% WP', 'quantity': '2g/L', 'per_hectare': '2kg/ha', 'method': 'Foliar spray'},
                        {'name': 'Metalaxyl 8% + Mancozeb 64% WP', 'quantity': '2g/L', 'per_hectare': '2kg/ha', 'method': 'Foliar spray'},
                        {'name': 'Copper Oxychloride 50% WP', 'quantity': '3g/L', 'per_hectare': '3kg/ha', 'method': 'Foliar spray'},
                        {'name': 'Carbendazim 50% WP', 'quantity': '1g/L', 'per_hectare': '1kg/ha', 'method': 'Foliar spray'}
                    ]
                },
                'Tuber_Rot': {
                    'symptoms': ['tuber rot', 'soft rotting tubers', 'foul smell from tubers', 'discolored tuber flesh'],
                    'conditions': {'temperature': (15, 25), 'humidity': (85, 95), 'soil_moisture': (60, 90)},
                    'treatment': [
                        '🧪 **Seed Treatment**: Carbendazim 50% WP @ 2g/kg seed tubers',
                        '🧪 **Soil Application**: Trichoderma viride @ 2kg/acre mixed with FYM',
                        '🧪 **Foliar Spray**: Mancozeb 75% WP @ 2g/L water (2kg/ha)',
                        '⏰ **Timing**: Apply at planting and repeat as needed',
                        '💧 **Application**: Seed treatment before planting, soil application at planting',
                        '🔄 **Frequency**: 2-3 applications per season',
                        '⚠️ **PHI**: 15 days before harvest'
                    ],
                    'sprays': [
                        {'name': 'Carbendazim 50% WP', 'quantity': '2g/kg', 'per_hectare': 'N/A', 'method': 'Seed treatment'},
                        {'name': 'Mancozeb 75% WP', 'quantity': '2g/L', 'per_hectare': '2kg/ha', 'method': 'Foliar spray'},
                        {'name': 'Trichoderma viride', 'quantity': '2kg/acre', 'per_hectare': 'N/A', 'method': 'Soil application'},
                        {'name': 'Thiophanate Methyl 70% WP', 'quantity': '1g/L', 'per_hectare': '1kg/ha', 'method': 'Foliar spray'}
                    ]
                }
            }
        }
        
        # Get diseases for the crop
        crop_diseases = disease_database.get(crop, {})
        
        # Analyze symptoms and conditions
        possible_diseases = []
        
        for disease_name, disease_info in crop_diseases.items():
            # Check symptoms match
            symptom_match = any(symptom.lower() in ' '.join(symptoms).lower() for symptom in disease_info['symptoms'])
            
            # Check environmental conditions
            conditions = disease_info['conditions']
            temp_match = conditions.get('temperature', (0, 50))
            humid_match = conditions.get('humidity', (0, 100))
            rain_match = conditions.get('rainfall', (0, 100))
            
            condition_match = (
                temp_match[0] <= temperature <= temp_match[1] and
                humid_match[0] <= humidity <= humid_match[1] and
                rain_match[0] <= rainfall <= rain_match[1]
            )
            
            if symptom_match or condition_match:
                possible_diseases.append({
                    'name': disease_name,
                    'symptoms': disease_info['symptoms'],
                    'treatment': disease_info['treatment'],
                    'sprays': disease_info.get('sprays', []),
                    'confidence': 'High' if symptom_match and condition_match else 'Medium'
                })
        
        # General recommendations if no specific disease identified
        if not possible_diseases:
            general_treatment = [
                "🩺 Consult local agricultural extension service",
                "🌱 Send leaf samples to diagnostic lab",
                "💧 Ensure proper irrigation and drainage",
                "🌾 Practice crop rotation",
                "🧪 Maintain balanced soil fertility",
                "🌿 Use disease-resistant varieties",
                "🚫 Avoid excessive nitrogen fertilization"
            ]
            
            possible_diseases.append({
                'name': 'Unknown/Undiagnosed',
                'symptoms': symptoms,
                'treatment': general_treatment,
                'confidence': 'Low'
            })
        
        # Prevention measures
        prevention = [
            "🌱 Use certified disease-free seeds",
            "🔄 Practice crop rotation (3-4 year cycle)",
            "🧹 Remove and destroy infected plant debris",
            "💧 Use proper irrigation methods (avoid overhead)",
            "🌾 Plant resistant varieties when available",
            "🧪 Maintain balanced soil pH and fertility",
            "👁️ Regular field monitoring and scouting"
        ]
        
        return {
            'crop': crop,
            'reported_symptoms': symptoms,
            'possible_diseases': possible_diseases,
            'prevention_measures': prevention,
            'environmental_conditions': {
                'temperature': temperature,
                'humidity': humidity,
                'rainfall': rainfall,
                'soil_moisture': soil_moisture
            }
        }

    def predict_disease_risks(self, crop, temperature, humidity, rainfall, soil_moisture, growth_stage):
        """Predict potential disease risks based on environmental conditions and growth stage"""
        
        # Disease risk prediction database
        risk_predictions = {
            'Rice': {
                'Early_Growth': {
                    'Blast': {'risk': 'Medium', 'conditions': {'temp': (25, 32), 'humid': (80, 100), 'rain': (10, 50)}},
                    'Bacterial_Blight': {'risk': 'Low', 'conditions': {'temp': (25, 30), 'humid': (70, 90), 'rain': (15, 40)}}
                },
                'Mid_Growth': {
                    'Blast': {'risk': 'High', 'conditions': {'temp': (25, 32), 'humid': (80, 100), 'rain': (10, 50)}},
                    'Sheath_Blight': {'risk': 'Medium', 'conditions': {'temp': (28, 35), 'humid': (85, 95), 'rain': (15, 40)}}
                },
                'Late_Growth': {
                    'Blast': {'risk': 'High', 'conditions': {'temp': (25, 32), 'humid': (80, 100), 'rain': (10, 50)}},
                    'Brown_Spot': {'risk': 'Medium', 'conditions': {'temp': (20, 30), 'humid': (70, 90), 'rain': (5, 25)}}
                }
            },
            'Wheat': {
                'Early_Growth': {
                    'Rust': {'risk': 'Low', 'conditions': {'temp': (15, 25), 'humid': (60, 80), 'rain': (5, 20)}},
                    'Powdery_Mildew': {'risk': 'Low', 'conditions': {'temp': (20, 25), 'humid': (40, 70), 'rain': (0, 10)}}
                },
                'Mid_Growth': {
                    'Rust': {'risk': 'High', 'conditions': {'temp': (15, 25), 'humid': (60, 80), 'rain': (5, 20)}},
                    'Powdery_Mildew': {'risk': 'Medium', 'conditions': {'temp': (20, 25), 'humid': (40, 70), 'rain': (0, 10)}}
                },
                'Late_Growth': {
                    'Rust': {'risk': 'High', 'conditions': {'temp': (15, 25), 'humid': (60, 80), 'rain': (5, 20)}},
                    'Septoria_Leaf_Blight': {'risk': 'Medium', 'conditions': {'temp': (15, 22), 'humid': (75, 95), 'rain': (10, 30)}}
                }
            },
            'Cotton': {
                'Early_Growth': {
                    'Bacterial_Blight': {'risk': 'Low', 'conditions': {'temp': (28, 35), 'humid': (70, 90), 'rain': (10, 30)}},
                    'Fusarium_Wilt': {'risk': 'Medium', 'conditions': {'temp': (24, 32), 'humid': (60, 80), 'soil_moisture': (30, 60)}}
                },
                'Mid_Growth': {
                    'Bacterial_Blight': {'risk': 'Medium', 'conditions': {'temp': (28, 35), 'humid': (70, 90), 'rain': (10, 30)}},
                    'Boll_Rot': {'risk': 'High', 'conditions': {'temp': (30, 40), 'humid': (80, 95), 'rain': (15, 35)}}
                },
                'Late_Growth': {
                    'Boll_Rot': {'risk': 'High', 'conditions': {'temp': (30, 40), 'humid': (80, 95), 'rain': (15, 35)}},
                    'Alternaria_Leaf_Spot': {'risk': 'Medium', 'conditions': {'temp': (25, 32), 'humid': (75, 90), 'rain': (10, 25)}}
                }
            },
            'Tomato': {
                'Early_Growth': {
                    'Late_Blight': {'risk': 'Low', 'conditions': {'temp': (15, 25), 'humid': (85, 100), 'rain': (20, 50)}},
                    'Fusarium_Wilt': {'risk': 'Medium', 'conditions': {'temp': (24, 32), 'humid': (60, 80), 'soil_moisture': (30, 60)}}
                },
                'Mid_Growth': {
                    'Late_Blight': {'risk': 'High', 'conditions': {'temp': (15, 25), 'humid': (85, 100), 'rain': (20, 50)}},
                    'Fruit_Rot': {'risk': 'Medium', 'conditions': {'temp': (20, 30), 'humid': (75, 95), 'rain': (15, 35)}}
                },
                'Late_Growth': {
                    'Late_Blight': {'risk': 'High', 'conditions': {'temp': (15, 25), 'humid': (85, 100), 'rain': (20, 50)}},
                    'Fruit_Rot': {'risk': 'High', 'conditions': {'temp': (20, 30), 'humid': (75, 95), 'rain': (15, 35)}}
                }
            },
            'Potato': {
                'Early_Growth': {
                    'Late_Blight': {'risk': 'Medium', 'conditions': {'temp': (10, 25), 'humid': (85, 100), 'rain': (15, 40)}},
                    'Blackleg': {'risk': 'Low', 'conditions': {'temp': (15, 25), 'humid': (70, 90), 'soil_moisture': (50, 80)}}
                },
                'Mid_Growth': {
                    'Late_Blight': {'risk': 'High', 'conditions': {'temp': (10, 25), 'humid': (85, 100), 'rain': (15, 40)}},
                    'Tuber_Rot': {'risk': 'Medium', 'conditions': {'temp': (15, 25), 'humid': (85, 95), 'soil_moisture': (60, 90)}}
                },
                'Late_Growth': {
                    'Late_Blight': {'risk': 'High', 'conditions': {'temp': (10, 25), 'humid': (85, 100), 'rain': (15, 40)}},
                    'Tuber_Rot': {'risk': 'High', 'conditions': {'temp': (15, 25), 'humid': (85, 95), 'soil_moisture': (60, 90)}}
                }
            }
        }
        
        # Get predictions for crop and growth stage
        crop_predictions = risk_predictions.get(crop, {})
        stage_predictions = crop_predictions.get(growth_stage, {})
        
        predicted_risks = []
        preventive_advice = []
        
        for disease, risk_info in stage_predictions.items():
            conditions = risk_info['conditions']
            
            # Calculate risk score based on current conditions
            risk_score = 0
            
            if 'temp' in conditions and conditions['temp'][0] <= temperature <= conditions['temp'][1]:
                risk_score += 1
            if 'humid' in conditions and conditions['humid'][0] <= humidity <= conditions['humid'][1]:
                risk_score += 1
            if 'rain' in conditions and conditions['rain'][0] <= rainfall <= conditions['rain'][1]:
                risk_score += 1
            if 'soil_moisture' in conditions and conditions['soil_moisture'][0] <= soil_moisture <= conditions['soil_moisture'][1]:
                risk_score += 1
            
            # Adjust risk level based on conditions match
            base_risk = risk_info['risk']
            if risk_score >= 3:
                current_risk = 'High'
            elif risk_score >= 2:
                current_risk = base_risk
            else:
                current_risk = 'Low'
            
            if current_risk != 'Low':
                predicted_risks.append({
                    'disease': disease,
                    'risk_level': current_risk,
                    'risk_score': risk_score,
                    'conditions_match': risk_score
                })
                
                # Add preventive advice
                preventive_advice.extend(self._get_preventive_measures(disease, crop))
        
        # Sort by risk level and score
        risk_order = {'High': 3, 'Medium': 2, 'Low': 1}
        predicted_risks.sort(key=lambda x: (risk_order.get(x['risk_level'], 0), x['risk_score']), reverse=True)
        
        # General monitoring advice
        monitoring_advice = [
            "👁️ **Regular Field Scouting**: Inspect crops every 3-4 days",
            "📝 **Symptom Recording**: Document any unusual symptoms immediately",
            "🌡️ **Weather Monitoring**: Track temperature, humidity, and rainfall patterns",
            "🔬 **Early Detection**: Act quickly at first sign of disease symptoms",
            "📞 **Expert Consultation**: Contact agricultural extension services when needed"
        ]
        
        return {
            'crop': crop,
            'growth_stage': growth_stage,
            'predicted_risks': predicted_risks,
            'preventive_advice': list(set(preventive_advice)),  # Remove duplicates
            'monitoring_advice': monitoring_advice,
            'environmental_conditions': {
                'temperature': temperature,
                'humidity': humidity,
                'rainfall': rainfall,
                'soil_moisture': soil_moisture
            }
        }
    
    def _get_preventive_measures(self, disease, crop):
        """Get preventive measures for specific diseases"""
        
        preventive_database = {
            'Blast': [
                "🌱 Use resistant varieties (e.g., IR64, MTU1010)",
                "💧 Avoid excessive nitrogen fertilization",
                "🌾 Maintain proper plant spacing for air circulation",
                "🧪 Apply preventive fungicide sprays before flowering"
            ],
            'Bacterial_Blight': [
                "🌱 Use certified disease-free seeds",
                "💧 Avoid overhead irrigation",
                "🧪 Apply copper-based bactericides preventively",
                "🌾 Practice field sanitation"
            ],
            'Rust': [
                "🌱 Plant rust-resistant varieties",
                "🌾 Avoid dense planting",
                "🧪 Apply preventive fungicide sprays at early growth stages",
                "🔄 Practice crop rotation with non-host crops"
            ],
            'Powdery_Mildew': [
                "🌱 Choose resistant varieties",
                "💧 Avoid overhead irrigation",
                "🌾 Improve air circulation through proper spacing",
                "🧪 Apply sulfur-based fungicides preventively"
            ],
            'Late_Blight': [
                "🌱 Use certified disease-free seed tubers",
                "💧 Ensure proper drainage",
                "🧪 Apply preventive fungicide sprays at regular intervals",
                "🌾 Remove volunteer potato plants"
            ],
            'Fusarium_Wilt': [
                "🌱 Use resistant varieties",
                "🧪 Apply soil fungicides before planting",
                "💧 Maintain proper soil pH (6.0-7.0)",
                "🔄 Practice long crop rotations (4-5 years)"
            ],
            'Boll_Rot': [
                "🌱 Select resistant cotton varieties",
                "💧 Avoid water stress during boll formation",
                "🧪 Apply preventive fungicide sprays at boll development",
                "🌾 Ensure proper plant nutrition"
            ],
            'Fruit_Rot': [
                "🌱 Use resistant varieties",
                "💧 Avoid fruit contact with soil",
                "🧪 Apply preventive fungicide sprays at fruit set",
                "🌾 Provide proper plant spacing"
            ],
            'Tuber_Rot': [
                "🌱 Use certified disease-free seed tubers",
                "🧪 Treat seeds with fungicides before planting",
                "💧 Ensure proper soil drainage",
                "🌾 Avoid harvesting when tubers are wet"
            ]
        }
        
        return preventive_database.get(disease, [
            "🌱 Use disease-resistant varieties",
            "🧪 Apply preventive chemical treatments",
            "💧 Maintain optimal growing conditions",
            "👁️ Regular field monitoring"
        ])
        """Diagnose crop diseases and provide treatment recommendations"""
        
        # Common crop diseases and their symptoms
        disease_database = {
            'Rice': {
                'Blast': {
                    'symptoms': ['white to gray lesions on leaves', 'diamond-shaped spots', 'neck blast'],
                    'conditions': {'temperature': (25, 32), 'humidity': (80, 100), 'rainfall': (10, 50)},
                    'treatment': [
                        '🧪 **Primary Spray**: Tricyclazole 75% WP @ 0.6g/L water (600g/ha)',
                        '🧪 **Alternative**: Carbendazim 50% WP @ 1g/L water (1kg/ha)',
                        '⏰ **Timing**: Apply at first symptom appearance, repeat every 10-14 days',
                        '💧 **Application**: Spray thoroughly on both sides of leaves',
                        '🔄 **Frequency**: 2-3 applications per season',
                        '⚠️ **PHI**: 14 days before harvest'
                    ],
                    'sprays': [
                        {'name': 'Tricyclazole 75% WP', 'quantity': '0.6g/L', 'per_hectare': '600g/ha', 'method': 'Foliar spray'},
                        {'name': 'Carbendazim 50% WP', 'quantity': '1g/L', 'per_hectare': '1kg/ha', 'method': 'Foliar spray'},
                        {'name': 'Validamycin 3% L', 'quantity': '2ml/L', 'per_hectare': '2L/ha', 'method': 'Foliar spray'}
                    ]
                },
                'Bacterial_Blight': {
                    'symptoms': ['water-soaked lesions', 'yellow halos', 'leaf wilting'],
                    'conditions': {'temperature': (25, 30), 'humidity': (70, 90), 'rainfall': (15, 40)},
                    'treatment': [
                        '🧪 **Primary Spray**: Copper Oxychloride 50% WP @ 3g/L water (3kg/ha)',
                        '🧪 **Alternative**: Streptomycin Sulphate 90% SP @ 0.5g/L water (500g/ha)',
                        '⏰ **Timing**: Apply at seedling stage, repeat every 10-15 days',
                        '💧 **Application**: Spray on leaves and sheath',
                        '🔄 **Frequency**: 3-4 applications per season',
                        '⚠️ **PHI**: 7 days before harvest'
                    ],
                    'sprays': [
                        {'name': 'Copper Oxychloride 50% WP', 'quantity': '3g/L', 'per_hectare': '3kg/ha', 'method': 'Foliar spray'},
                        {'name': 'Streptomycin Sulphate 90% SP', 'quantity': '0.5g/L', 'per_hectare': '500g/ha', 'method': 'Foliar spray'},
                        {'name': 'Plantomycin 10% WP', 'quantity': '1g/L', 'per_hectare': '1kg/ha', 'method': 'Foliar spray'}
                    ]
                }
            },
            'Wheat': {
                'Rust': {
                    'symptoms': ['orange to reddish-brown pustules', 'yellowing leaves'],
                    'conditions': {'temperature': (15, 25), 'humidity': (60, 80), 'rainfall': (5, 20)},
                    'treatment': [
                        '🧪 **Primary Spray**: Propiconazole 25% EC @ 1ml/L water (1L/ha)',
                        '🧪 **Alternative**: Hexaconazole 5% EC @ 2ml/L water (2L/ha)',
                        '⏰ **Timing**: Apply at flag leaf emergence, repeat if needed',
                        '💧 **Application**: Thorough coverage of leaves and stems',
                        '🔄 **Frequency**: 1-2 applications per season',
                        '⚠️ **PHI**: 30 days before harvest'
                    ],
                    'sprays': [
                        {'name': 'Propiconazole 25% EC', 'quantity': '1ml/L', 'per_hectare': '1L/ha', 'method': 'Foliar spray'},
                        {'name': 'Hexaconazole 5% EC', 'quantity': '2ml/L', 'per_hectare': '2L/ha', 'method': 'Foliar spray'},
                        {'name': 'Tebuconazole 25.9% EC', 'quantity': '1ml/L', 'per_hectare': '1L/ha', 'method': 'Foliar spray'}
                    ]
                },
                'Powdery_Mildew': {
                    'symptoms': ['white powdery coating', 'leaf curling', 'stunted growth'],
                    'conditions': {'temperature': (20, 25), 'humidity': (40, 70), 'rainfall': (0, 10)},
                    'treatment': [
                        '🧪 **Primary Spray**: Sulphur 80% WDG @ 2g/L water (2kg/ha)',
                        '🧪 **Alternative**: Karathane 40% EC @ 1ml/L water (1L/ha)',
                        '⏰ **Timing**: Apply at first sign of disease, repeat every 10-15 days',
                        '💧 **Application**: Spray on both leaf surfaces',
                        '🔄 **Frequency**: 2-3 applications per season',
                        '⚠️ **PHI**: 15 days before harvest'
                    ],
                    'sprays': [
                        {'name': 'Sulphur 80% WDG', 'quantity': '2g/L', 'per_hectare': '2kg/ha', 'method': 'Foliar spray'},
                        {'name': 'Karathane 40% EC', 'quantity': '1ml/L', 'per_hectare': '1L/ha', 'method': 'Foliar spray'},
                        {'name': 'Dinocap 48% EC', 'quantity': '2ml/L', 'per_hectare': '2L/ha', 'method': 'Foliar spray'}
                    ]
                }
            },
            'Cotton': {
                'Bacterial_Blight': {
                    'symptoms': ['angular leaf spots', 'dark lesions', 'boll rot'],
                    'conditions': {'temperature': (28, 35), 'humidity': (70, 90), 'rainfall': (10, 30)},
                    'treatment': [
                        '🧪 **Primary Spray**: Streptocycline 90% SP @ 1g/L water (1kg/ha)',
                        '🧪 **Alternative**: Copper Oxychloride 50% WP @ 3g/L water (3kg/ha)',
                        '⏰ **Timing**: Apply at square formation, repeat every 10-15 days',
                        '💧 **Application**: Spray on leaves, squares, and bolls',
                        '🔄 **Frequency**: 3-4 applications per season',
                        '⚠️ **PHI**: 10 days before harvest'
                    ],
                    'sprays': [
                        {'name': 'Streptocycline 90% SP', 'quantity': '1g/L', 'per_hectare': '1kg/ha', 'method': 'Foliar spray'},
                        {'name': 'Copper Oxychloride 50% WP', 'quantity': '3g/L', 'per_hectare': '3kg/ha', 'method': 'Foliar spray'},
                        {'name': 'Plantomycin 10% WP', 'quantity': '1g/L', 'per_hectare': '1kg/ha', 'method': 'Foliar spray'}
                    ]
                },
                'Boll_Rot': {
                    'symptoms': ['boll rot', 'dark lesions on bolls', 'rotting bolls', 'premature boll opening'],
                    'conditions': {'temperature': (30, 40), 'humidity': (80, 95), 'rainfall': (15, 35)},
                    'treatment': [
                        '🧪 **Primary Spray**: Carbendazim 50% WP @ 1g/L water (1kg/ha)',
                        '🧪 **Alternative**: Mancozeb 75% WP @ 2g/L water (2kg/ha)',
                        '🧪 **Fungicide Mix**: Carbendazim + Copper Oxychloride @ 0.5g/L + 1.5g/L water (750g/ha + 1.5kg/ha)',
                        '⏰ **Timing**: Apply at boll formation stage, repeat every 10-12 days',
                        '💧 **Application**: Thorough coverage of bolls and surrounding areas',
                        '🔄 **Frequency**: 3-4 applications during boll development',
                        '⚠️ **PHI**: 15 days before harvest'
                    ],
                    'sprays': [
                        {'name': 'Carbendazim 50% WP', 'quantity': '1g/L', 'per_hectare': '1kg/ha', 'method': 'Foliar spray'},
                        {'name': 'Mancozeb 75% WP', 'quantity': '2g/L', 'per_hectare': '2kg/ha', 'method': 'Foliar spray'},
                        {'name': 'Thiophanate Methyl 70% WP', 'quantity': '1g/L', 'per_hectare': '1kg/ha', 'method': 'Foliar spray'},
                        {'name': 'Copper Oxychloride 50% WP', 'quantity': '3g/L', 'per_hectare': '3kg/ha', 'method': 'Foliar spray'}
                    ]
                }
            },
            'Tomato': {
                'Late_Blight': {
                    'symptoms': ['dark lesions on leaves', 'white mold on undersides', 'fruit rot'],
                    'conditions': {'temperature': (15, 25), 'humidity': (85, 100), 'rainfall': (20, 50)},
                    'treatment': [
                        '🧪 **Primary Spray**: Mancozeb 75% WP @ 2g/L water (2kg/ha)',
                        '🧪 **Alternative**: Chlorothalonil 75% WP @ 2g/L water (2kg/ha)',
                        '🧪 **Systemic**: Metalaxyl 8% + Mancozeb 64% WP @ 2g/L water (2kg/ha)',
                        '⏰ **Timing**: Apply at first symptom, repeat every 7-10 days',
                        '💧 **Application**: Spray on leaves, stems, and fruits',
                        '🔄 **Frequency**: 4-6 applications per season',
                        '⚠️ **PHI**: 5 days before harvest'
                    ],
                    'sprays': [
                        {'name': 'Mancozeb 75% WP', 'quantity': '2g/L', 'per_hectare': '2kg/ha', 'method': 'Foliar spray'},
                        {'name': 'Chlorothalonil 75% WP', 'quantity': '2g/L', 'per_hectare': '2kg/ha', 'method': 'Foliar spray'},
                        {'name': 'Metalaxyl 8% + Mancozeb 64% WP', 'quantity': '2g/L', 'per_hectare': '2kg/ha', 'method': 'Foliar spray'},
                        {'name': 'Copper Oxychloride 50% WP', 'quantity': '3g/L', 'per_hectare': '3kg/ha', 'method': 'Foliar spray'}
                    ]
                },
                'Fusarium_Wilt': {
                    'symptoms': ['yellowing leaves', 'wilting', 'brown vascular discoloration'],
                    'conditions': {'temperature': (24, 32), 'humidity': (60, 80), 'soil_moisture': (30, 60)},
                    'treatment': [
                        '🧪 **Soil Treatment**: Carbendazim 50% WP @ 1g/L water (1kg/ha) as drench',
                        '🧪 **Foliar Spray**: Validamycin 3% L @ 2ml/L water (2L/ha)',
                        '🧪 **Preventive**: Trichoderma viride @ 10g/kg seed treatment',
                        '⏰ **Timing**: Apply at transplanting and repeat monthly',
                        '💧 **Application**: Soil drench followed by foliar spray',
                        '🔄 **Frequency**: 3-4 applications per season',
                        '⚠️ **PHI**: 7 days before harvest'
                    ],
                    'sprays': [
                        {'name': 'Carbendazim 50% WP', 'quantity': '1g/L', 'per_hectare': '1kg/ha', 'method': 'Soil drench'},
                        {'name': 'Validamycin 3% L', 'quantity': '2ml/L', 'per_hectare': '2L/ha', 'method': 'Foliar spray'},
                        {'name': 'Thiophanate Methyl 70% WP', 'quantity': '1g/L', 'per_hectare': '1kg/ha', 'method': 'Foliar spray'},
                        {'name': 'Trichoderma viride', 'quantity': '10g/kg', 'per_hectare': 'N/A', 'method': 'Seed treatment'}
                    ]
                },
                'Fruit_Rot': {
                    'symptoms': ['fruit rot', 'dark spots on fruits', 'soft rotting fruits', 'fruit drop'],
                    'conditions': {'temperature': (20, 30), 'humidity': (75, 95), 'rainfall': (15, 35)},
                    'treatment': [
                        '🧪 **Primary Spray**: Carbendazim 50% WP @ 1g/L water (1kg/ha)',
                        '🧪 **Alternative**: Mancozeb 75% WP @ 2g/L water (2kg/ha)',
                        '🧪 **Combination**: Carbendazim + Mancozeb @ 0.5g/L + 1g/L water (500g/ha + 1kg/ha)',
                        '⏰ **Timing**: Apply at fruit setting, repeat every 10-12 days',
                        '💧 **Application**: Thorough coverage of fruits and calyx',
                        '🔄 **Frequency**: 3-4 applications during fruit development',
                        '⚠️ **PHI**: 7 days before harvest'
                    ],
                    'sprays': [
                        {'name': 'Carbendazim 50% WP', 'quantity': '1g/L', 'per_hectare': '1kg/ha', 'method': 'Foliar spray'},
                        {'name': 'Mancozeb 75% WP', 'quantity': '2g/L', 'per_hectare': '2kg/ha', 'method': 'Foliar spray'},
                        {'name': 'Thiophanate Methyl 70% WP', 'quantity': '1g/L', 'per_hectare': '1kg/ha', 'method': 'Foliar spray'},
                        {'name': 'Copper Oxychloride 50% WP', 'quantity': '3g/L', 'per_hectare': '3kg/ha', 'method': 'Foliar spray'}
                    ]
                }
            },
            'Potato': {
                'Late_Blight': {
                    'symptoms': ['dark water-soaked spots', 'white fungal growth', 'tuber rot'],
                    'conditions': {'temperature': (10, 25), 'humidity': (85, 100), 'rainfall': (15, 40)},
                    'treatment': [
                        '🧪 **Primary Spray**: Chlorothalonil 75% WP @ 2g/L water (2kg/ha)',
                        '🧪 **Alternative**: Mancozeb 75% WP @ 2g/L water (2kg/ha)',
                        '🧪 **Systemic**: Metalaxyl 8% + Mancozeb 64% WP @ 2g/L water (2kg/ha)',
                        '🧪 **Protectant**: Copper Oxychloride 50% WP @ 3g/L water (3kg/ha)',
                        '⏰ **Timing**: Apply at 4-6 week intervals starting from emergence',
                        '💧 **Application**: Spray on foliage, avoid tubers',
                        '🔄 **Frequency**: 4-6 applications per season',
                        '⚠️ **PHI**: 7 days before harvest'
                    ],
                    'sprays': [
                        {'name': 'Chlorothalonil 75% WP', 'quantity': '2g/L', 'per_hectare': '2kg/ha', 'method': 'Foliar spray'},
                        {'name': 'Mancozeb 75% WP', 'quantity': '2g/L', 'per_hectare': '2kg/ha', 'method': 'Foliar spray'},
                        {'name': 'Metalaxyl 8% + Mancozeb 64% WP', 'quantity': '2g/L', 'per_hectare': '2kg/ha', 'method': 'Foliar spray'},
                        {'name': 'Copper Oxychloride 50% WP', 'quantity': '3g/L', 'per_hectare': '3kg/ha', 'method': 'Foliar spray'},
                        {'name': 'Carbendazim 50% WP', 'quantity': '1g/L', 'per_hectare': '1kg/ha', 'method': 'Foliar spray'}
                    ]
                },
                'Tuber_Rot': {
                    'symptoms': ['tuber rot', 'soft rotting tubers', 'foul smell from tubers', 'discolored tuber flesh'],
                    'conditions': {'temperature': (15, 25), 'humidity': (85, 95), 'soil_moisture': (60, 90)},
                    'treatment': [
                        '🧪 **Seed Treatment**: Carbendazim 50% WP @ 2g/kg seed tubers',
                        '🧪 **Soil Application**: Trichoderma viride @ 2kg/acre mixed with FYM',
                        '🧪 **Foliar Spray**: Mancozeb 75% WP @ 2g/L water (2kg/ha)',
                        '⏰ **Timing**: Apply at planting and repeat as needed',
                        '💧 **Application**: Seed treatment before planting, soil application at planting',
                        '🔄 **Frequency**: 2-3 applications per season',
                        '⚠️ **PHI**: 15 days before harvest'
                    ],
                    'sprays': [
                        {'name': 'Carbendazim 50% WP', 'quantity': '2g/kg', 'per_hectare': 'N/A', 'method': 'Seed treatment'},
                        {'name': 'Mancozeb 75% WP', 'quantity': '2g/L', 'per_hectare': '2kg/ha', 'method': 'Foliar spray'},
                        {'name': 'Trichoderma viride', 'quantity': '2kg/acre', 'per_hectare': 'N/A', 'method': 'Soil application'},
                        {'name': 'Thiophanate Methyl 70% WP', 'quantity': '1g/L', 'per_hectare': '1kg/ha', 'method': 'Foliar spray'}
                    ]
                }
            }
        }
        
        # Get diseases for the crop
        crop_diseases = disease_database.get(crop, {})
        
        # Analyze symptoms and conditions
        possible_diseases = []
        
        for disease_name, disease_info in crop_diseases.items():
            # Check symptoms match
            symptom_match = any(symptom.lower() in ' '.join(symptoms).lower() for symptom in disease_info['symptoms'])
            
            # Check environmental conditions
            conditions = disease_info['conditions']
            temp_match = conditions.get('temperature', (0, 50))
            humid_match = conditions.get('humidity', (0, 100))
            rain_match = conditions.get('rainfall', (0, 100))
            
            condition_match = (
                temp_match[0] <= temperature <= temp_match[1] and
                humid_match[0] <= humidity <= humid_match[1] and
                rain_match[0] <= rainfall <= rain_match[1]
            )
            
            if symptom_match or condition_match:
                possible_diseases.append({
                    'name': disease_name,
                    'symptoms': disease_info['symptoms'],
                    'treatment': disease_info['treatment'],
                    'sprays': disease_info.get('sprays', []),
                    'confidence': 'High' if symptom_match and condition_match else 'Medium'
                })
        
        # General recommendations if no specific disease identified
        if not possible_diseases:
            general_treatment = [
                "🩺 Consult local agricultural extension service",
                "🌱 Send leaf samples to diagnostic lab",
                "💧 Ensure proper irrigation and drainage",
                "🌾 Practice crop rotation",
                "🧪 Maintain balanced soil fertility",
                "🌿 Use disease-resistant varieties",
                "🚫 Avoid excessive nitrogen fertilization"
            ]
            
            possible_diseases.append({
                'name': 'Unknown/Undiagnosed',
                'symptoms': symptoms,
                'treatment': general_treatment,
                'confidence': 'Low'
            })
        
        # Prevention measures
        prevention = [
            "🌱 Use certified disease-free seeds",
            "🔄 Practice crop rotation (3-4 year cycle)",
            "🧹 Remove and destroy infected plant debris",
            "💧 Use proper irrigation methods (avoid overhead)",
            "🌾 Plant resistant varieties when available",
            "🧪 Maintain balanced soil pH and fertility",
            "👁️ Regular field monitoring and scouting"
        ]
        
        return {
            'crop': crop,
            'reported_symptoms': symptoms,
            'possible_diseases': possible_diseases,
            'prevention_measures': prevention,
            'environmental_conditions': {
                'temperature': temperature,
                'humidity': humidity,
                'rainfall': rainfall,
                'soil_moisture': soil_moisture
            }
        }


# =====================================================
# 8. MONTHLY CROP REPORT GENERATOR
# =====================================================

class MonthlyCropReport:
    def generate_report(self, crop, month, area, yield_prediction, soil_health, irrigation_data, weather_data, diseases=None, disease_predictions=None):
        """Generate comprehensive monthly crop report"""
        
        # Month-wise crop growth stages
        growth_stages = {
            'Rice': {
                1: 'Land Preparation', 2: 'Sowing/Transplanting', 3: 'Tillering', 4: 'Panicle Initiation',
                5: 'Flowering', 6: 'Grain Filling', 7: 'Maturity/Harvest', 8: 'Post-Harvest'
            },
            'Wheat': {
                1: 'Sowing', 2: 'Germination', 3: 'Tillering', 4: 'Jointing', 5: 'Flowering',
                6: 'Grain Filling', 7: 'Maturity/Harvest', 8: 'Post-Harvest'
            },
            'Cotton': {
                1: 'Sowing', 2: 'Germination', 3: 'Square Formation', 4: 'Flowering',
                5: 'Boll Formation', 6: 'Boll Opening', 7: 'Harvest', 8: 'Post-Harvest'
            },
            'Maize': {
                1: 'Sowing', 2: 'Germination', 3: 'Knee High', 4: 'Tasseling', 5: 'Silking',
                6: 'Grain Filling', 7: 'Maturity/Harvest', 8: 'Post-Harvest'
            },
            'Tomato': {
                1: 'Seedling', 2: 'Transplanting', 3: 'Vegetative Growth', 4: 'Flowering',
                5: 'Fruit Set', 6: 'Fruit Development', 7: 'Harvest', 8: 'Post-Harvest'
            },
            'Potato': {
                1: 'Planting', 2: 'Emergence', 3: 'Tuber Initiation', 4: 'Tuber Bulking',
                5: 'Maturity', 6: 'Harvest', 7: 'Post-Harvest', 8: 'Storage'
            }
        }
        
        # Get current growth stage
        crop_stages = growth_stages.get(crop, {i: f'Month {i}' for i in range(1, 9)})
        current_stage = crop_stages.get(month, f'Month {month}')
        
        # Monthly activities and recommendations
        monthly_activities = {
            'Rice': {
                1: ['Land preparation and puddling', 'Seed treatment', 'Nursery preparation'],
                2: ['Transplanting (25-30 days old seedlings)', 'First irrigation', 'Weed control'],
                3: ['Fertilizer application (N)', 'Pest monitoring', 'Irrigation management'],
                4: ['Fertilizer application (K)', 'Disease monitoring', 'Water management'],
                5: ['Flower induction', 'Pest control', 'Nutrient spray'],
                6: ['Grain filling', 'Irrigation scheduling', 'Disease prevention'],
                7: ['Harvest preparation', 'Final irrigation', 'Quality assessment'],
                8: ['Threshing', 'Storage preparation', 'Next crop planning']
            },
            'Wheat': {
                1: ['Field preparation', 'Seed treatment', 'Sowing'],
                2: ['Germination monitoring', 'First irrigation', 'Weed control'],
                3: ['Fertilizer application', 'Pest monitoring', 'Irrigation'],
                4: ['Jointing stage management', 'Disease monitoring', 'Top dressing'],
                5: ['Flowering management', 'Irrigation scheduling', 'Pest control'],
                6: ['Grain development', 'Water stress monitoring', 'Nutrient management'],
                7: ['Harvest preparation', 'Final irrigation', 'Quality check'],
                8: ['Threshing', 'Storage', 'Crop rotation planning']
            }
        }
        
        activities = monthly_activities.get(crop, {}).get(month, ['General crop monitoring', 'Irrigation management', 'Pest and disease monitoring'])
        
        # Health assessment - include disease predictions
        base_health = (soil_health['score'] + (100 - irrigation_data['daily_water_need']) + weather_data.get('favorable_score', 80)) / 3
        
        # Adjust health score based on disease predictions
        disease_penalty = 0
        if disease_predictions and disease_predictions.get('predicted_risks'):
            high_risks = [r for r in disease_predictions['predicted_risks'] if r['risk_level'] == 'High']
            medium_risks = [r for r in disease_predictions['predicted_risks'] if r['risk_level'] == 'Medium']
            disease_penalty = len(high_risks) * 15 + len(medium_risks) * 7
        
        health_score = max(0, base_health - disease_penalty)
        
        if health_score >= 80:
            health_status = "EXCELLENT"
            health_color = "🟢"
        elif health_score >= 60:
            health_status = "GOOD"
            health_color = "🟡"
        else:
            health_status = "NEEDS ATTENTION"
            health_color = "🔴"
        
        # Risk assessment - include disease predictions
        risks = []
        if irrigation_data['urgency'] == 'URGENT':
            risks.append("💧 Water stress - immediate irrigation needed")
        if soil_health['score'] < 60:
            risks.append("🧪 Soil nutrient deficiency")
        if diseases and len(diseases) > 0:
            risks.append("🦠 Active disease symptoms detected")
        
        # Add disease prediction risks
        if disease_predictions and disease_predictions.get('predicted_risks'):
            high_risks = [r for r in disease_predictions['predicted_risks'] if r['risk_level'] == 'High']
            medium_risks = [r for r in disease_predictions['predicted_risks'] if r['risk_level'] == 'Medium']
            
            if high_risks:
                risks.append(f"🚨 High disease risk: {', '.join([r['disease'] for r in high_risks])}")
            if medium_risks:
                risks.append(f"⚠️ Medium disease risk: {', '.join([r['disease'] for r in medium_risks])}")
        
        # Next month predictions
        next_month = month + 1 if month < 12 else 1
        next_stage = crop_stages.get(next_month, f'Month {next_month}')
        
        # Financial projection (basic)
        estimated_value = yield_prediction * self._get_crop_price(crop)
        
        report = {
            'month': month,
            'crop': crop,
            'area': area,
            'current_growth_stage': current_stage,
            'health_score': health_score,
            'health_status': health_status,
            'health_color': health_color,
            'monthly_activities': activities,
            'risks_identified': risks,
            'yield_projection': yield_prediction,
            'estimated_value': estimated_value,
            'next_month_stage': next_stage,
            'recommendations': self._generate_monthly_recommendations(crop, month, health_score, risks, disease_predictions)
        }
        
        return report
    
    def _get_crop_price(self, crop):
        """Get approximate crop prices (₹/ton)"""
        prices = {
            'Rice': 20000, 'Wheat': 18000, 'Cotton': 45000, 'Maize': 15000,
            'Sugarcane': 2500, 'Pulses': 40000, 'Groundnut': 35000,
            'Potato': 8000, 'Tomato': 12000, 'Onion': 10000
        }
        return prices.get(crop, 15000)
    
    def _generate_monthly_recommendations(self, crop, month, health_score, risks, disease_predictions=None):
        """Generate specific recommendations for the month"""
        recommendations = []
        
        # Base recommendations
        recommendations.append(f"📅 Focus on {crop} growth stage activities for Month {month}")
        
        if health_score < 70:
            recommendations.append("🔍 Increase monitoring frequency - check crops every 3-4 days")
        
        if 'Water stress' in str(risks):
            recommendations.append("💧 Prioritize irrigation scheduling and soil moisture monitoring")
        
        if 'Soil nutrient' in str(risks):
            recommendations.append("🧪 Conduct soil test and apply recommended fertilizers")
        
        if 'Disease risk' in str(risks) or 'disease symptoms' in str(risks).lower():
            recommendations.append("🦠 Implement preventive disease management practices")
            if disease_predictions and disease_predictions.get('preventive_advice'):
                recommendations.extend([f"• {advice}" for advice in disease_predictions['preventive_advice'][:3]])  # Top 3 preventive measures
        
        # Add disease monitoring recommendations
        if disease_predictions and disease_predictions.get('monitoring_advice'):
            recommendations.extend([f"👁️ {advice}" for advice in disease_predictions['monitoring_advice'][:2]])  # Top 2 monitoring tips
        
        # Month-specific recommendations
        if month in [3, 4, 5]:  # Peak growing season
            recommendations.append("🌱 Critical growth period - ensure optimal nutrition and water")
        
        if month in [6, 7, 8]:  # Pre-harvest
            recommendations.append("📊 Prepare for harvest - monitor quality parameters")
        
        return recommendations


# =====================================================
# 6. MAIN APPLICATION (Updated)
# =====================================================

def print_header():
    """Print application header"""
    print("\n" + "="*60)
    print("🌾 AI-POWERED PERSONAL FARMING ASSISTANT 🌾")
    print("="*60)
    print("Smart Agriculture through Artificial Intelligence")
    print("="*60 + "\n")


def main():
    """Main application"""
    print_header()
    
    # Initialize all systems
    crop_system = CropRecommendationSystem()
    soil_analyzer = SoilHealthAnalyzer()
    irrigation_advisor = SmartIrrigationAdvisor()
    weather_advisory = WeatherAdvisory()
    yield_predictor = YieldPredictor()
    
    # Use sample data for demonstration
    print("Using sample data for demonstration...")
    N, P, K, ph = 90, 42, 43, 6.5
    temperature, humidity, rainfall, wind_speed = 28, 75, 120, 15
    area, soil_moisture = 2.5, 45
    
    print("\n" + "="*60)
    print("🤖 AI ANALYSIS IN PROGRESS...")
    print("="*60)
    
    # 1. Crop Recommendation
    recommended_crop, confidence = crop_system.recommend_crop(
        N, P, K, temperature, humidity, ph, rainfall
    )
    print(f"\n🌱 RECOMMENDED CROP: {recommended_crop}")
    print(f"   Confidence: {confidence:.1f}%")
    print(f"   This crop is best suited for your soil and climate conditions")
    
    # 2. Soil Health Analysis
    soil_data = soil_analyzer.analyze_soil(N, P, K, ph)
    print("\n🧪 SOIL HEALTH ANALYSIS")
    print("=" * 50)
    print(f"Nitrogen (N): {N} - {soil_data['n_status']}")
    print(f"Phosphorus (P): {P} - {soil_data['p_status']}")
    print(f"Potassium (K): {K} - {soil_data['k_status']}")
    print(f"pH Level: {ph} - {soil_data['ph_status']}")
    print(f"\n📊 Overall Soil Health Score: {soil_data['score']:.1f}/100")
    print(f"✅ Status: {soil_data['status']}")
    print("\n💊 FERTILIZER RECOMMENDATIONS:")
    for rec in soil_data['recommendations']:
        print(rec)
    soil_score = soil_data['score']
    
    # 3. Irrigation Advisory
    irrigation_data = irrigation_advisor.calculate_water_requirement(
        recommended_crop, area, temperature, humidity, rainfall, soil_moisture
    )
    print("\n💧 SMART IRRIGATION ADVISORY")
    print("=" * 50)
    print(f"Crop: {irrigation_data['crop']}")
    print(f"Area: {irrigation_data['area']} hectares")
    print(f"Base Water Need: {irrigation_data['base_requirement']} mm/day")
    print(f"Current Soil Moisture: {irrigation_data['soil_moisture']}%")
    print(f"Recent Rainfall: {irrigation_data['rainfall']} mm")
    print(f"\n💧 Daily Water Requirement: {irrigation_data['daily_water_need']:.2f} mm/day")
    print(f"💧 Total Water Needed: {irrigation_data['total_water']:.2f} cubic meters/day")
    print(f"⏰ Irrigation Urgency: {irrigation_data['urgency']}")
    print("\n📅 IRRIGATION SCHEDULE:")
    print(irrigation_data['schedule'])
    water_need, total_water = irrigation_data['daily_water_need'], irrigation_data['total_water']
    
    # 4. Weather Advisory
    weather_data = weather_advisory.provide_advisory(temperature, humidity, rainfall, wind_speed)
    print("\n🌦️  WEATHER-BASED FARMING ADVISORY")
    print("=" * 50)
    print(f"Temperature: {weather_data['temperature']}°C")
    print(f"Humidity: {weather_data['humidity']}%")
    print(f"Rainfall: {weather_data['rainfall']} mm")
    print(f"Wind Speed: {weather_data['wind_speed']} km/h")
    print("\n📋 RECOMMENDATIONS:")
    for i, advisory in enumerate(weather_data['advisories'], 1):
        print(f"{i}. {advisory}")
    
    # 5. Yield Prediction
    yield_per_hectare, total_yield = yield_predictor.predict_yield(
        recommended_crop, area, N, P, K, rainfall, temperature
    )
    
    # Summary Report
    print("\n" + "="*60)
    print("📊 FARMING ASSISTANT SUMMARY REPORT")
    print("="*60)
    print(f"✅ Best Crop: {recommended_crop}")
    print(f"✅ Soil Health Score: {soil_score:.1f}/100")
    print(f"✅ Daily Water Need: {water_need:.2f} mm")
    print(f"✅ Expected Yield: {yield_per_hectare:.2f} tons/hectare")
    print(f"✅ Total Production: {total_yield:.2f} tons")
    print("="*60)
    print("\n✨ Thank you for using AI Farming Assistant!")
    print("🌾 Happy Farming! 🌾\n")


if __name__ == "__main__":
    main()