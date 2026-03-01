import streamlit as st
import numpy as np
import pandas as pd
from farming_assistant import (
    CropRecommendationSystem,
    SoilHealthAnalyzer,
    SmartIrrigationAdvisor,
    WeatherAdvisory,
    YieldPredictor,
    FertilizerSprayingAdvisor,
    DiseaseManagementAdvisor,
    MonthlyCropReport
)
from gtts import gTTS
import tempfile
import os
from deep_translator import GoogleTranslator

# Contact information
email = "lokeshnemala48@gmail.com"

# Page configuration
st.set_page_config(
    page_title="AI Farming Assistant",
    page_icon="🌾",
    layout="wide"
)

# Title
st.title("🌾 AI-Powered Personal Farming Assistant")
st.markdown("Smart Agriculture through Artificial Intelligence")

# Sidebar for inputs
st.sidebar.header("📝 Farm Parameters")

# Soil Parameters
st.sidebar.subheader("🧪 Soil Parameters")
N = st.sidebar.slider("Nitrogen (N) content", 0, 140, 90)
P = st.sidebar.slider("Phosphorus (P) content", 0, 145, 42)
K = st.sidebar.slider("Potassium (K) content", 0, 205, 43)
ph = st.sidebar.slider("Soil pH", 3.5, 9.5, 6.5)

# Weather Parameters
st.sidebar.subheader("🌦️ Weather Parameters")
temperature = st.sidebar.slider("Temperature (°C)", -10, 50, 28)
humidity = st.sidebar.slider("Humidity (%)", 0, 100, 75)
rainfall = st.sidebar.slider("Recent Rainfall (mm)", 0, 500, 120)
wind_speed = st.sidebar.slider("Wind Speed (km/h)", 0, 100, 15)

# Farm Details
st.sidebar.subheader("🏡 Farm Details")
area = st.sidebar.number_input("Farm area (hectares)", 0.1, 1000.0, 2.5)
soil_moisture = st.sidebar.slider("Current soil moisture (%)", 0, 100, 45)

# Additional Inputs for New Features
st.sidebar.subheader("🌱 Crop Management")
growth_stage = st.sidebar.selectbox("Current growth stage", 
                                   ["Basal", "Early_Growth", "Mid_Growth", "Late_Growth", 
                                    "Flowering", "Fruit_Development", "Maturity", "Harvest"])
current_month = st.sidebar.slider("Current month (1-12)", 1, 12, 6)

# Disease Monitoring
st.sidebar.subheader("🦠 Disease Monitoring")
disease_symptoms = st.sidebar.multiselect("Observed symptoms (if any)", 
                                         ["white to gray lesions on leaves", "diamond-shaped spots", "neck blast",
                                          "water-soaked lesions", "yellow halos", "leaf wilting",
                                          "orange to reddish-brown pustules", "yellowing leaves",
                                          "white powdery coating", "leaf curling", "stunted growth",
                                          "angular leaf spots", "dark lesions", "boll rot",
                                          "dark lesions on leaves", "white mold on undersides", "fruit rot",
                                          "wilting", "brown vascular discoloration",
                                          "dark water-soaked spots", "white fungal growth", "tuber rot",
                                          "Other"],
                                         default=[])

# Language Selection for Voice Output
st.sidebar.subheader("🔊 Voice Language")
voice_language = st.sidebar.selectbox("Select language for voice output", ["English", "Telugu"])

# Crop Suitability Check
st.sidebar.subheader("🌱 Check Crop Suitability")
check_crop = st.sidebar.selectbox("Select crop to check suitability", 
                                  ["Rice", "Wheat", "Cotton", "Maize", "Sugarcane", 
                                   "Pulses", "Groundnut", "Potato", "Tomato", "Onion",
                                   "Chili", "Brinjal"])
check_suitability = st.sidebar.button("🔍 Check Suitability")

# Analyze button
analyze_data = st.sidebar.button("🚀 Analyze Farm Data", type="primary")

# Initialize systems (do this once)
@st.cache_resource
def load_systems():
    crop_system = CropRecommendationSystem()
    soil_analyzer = SoilHealthAnalyzer()
    irrigation_advisor = SmartIrrigationAdvisor()
    weather_advisory = WeatherAdvisory()
    yield_predictor = YieldPredictor()
    fertilizer_advisor = FertilizerSprayingAdvisor()
    disease_advisor = DiseaseManagementAdvisor()
    monthly_report = MonthlyCropReport()
    return crop_system, soil_analyzer, irrigation_advisor, weather_advisory, yield_predictor, fertilizer_advisor, disease_advisor, monthly_report

crop_system, soil_analyzer, irrigation_advisor, weather_advisory, yield_predictor, fertilizer_advisor, disease_advisor, monthly_report = load_systems()

if analyze_data:

    st.header("🤖 AI Analysis Results")

    # Progress bar
    progress_bar = st.progress(0)
    status_text = st.empty()

    # 1. Crop Recommendation
    status_text.text("🌱 Training crop recommendation model...")
    recommended_crop, confidence = crop_system.recommend_crop(
        N, P, K, temperature, humidity, ph, rainfall
    )
    progress_bar.progress(20)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("🌱 Recommended Crop")
        st.success(f"**{recommended_crop}**")
        st.info(f"Confidence: {confidence:.1f}%")
    progress_bar.progress(40)

    # 2. Soil Health Analysis
    status_text.text("🧪 Analyzing soil health...")
    soil_data = soil_analyzer.analyze_soil(N, P, K, ph)
    progress_bar.progress(60)

    with col2:
        st.subheader("🧪 Soil Health Analysis")
        st.metric("Overall Score", f"{soil_data['score']:.1f}/100")
        if soil_data['score'] >= 80:
            st.success(soil_data['status'])
        elif soil_data['score'] >= 60:
            st.warning(soil_data['status'])
        else:
            st.error(soil_data['status'])
        
        st.write("**Nutrient Status:**")
        st.write(f"- Nitrogen: {soil_data['n_status']}")
        st.write(f"- Phosphorus: {soil_data['p_status']}")
        st.write(f"- Potassium: {soil_data['k_status']}")
        st.write(f"- pH: {soil_data['ph_status']}")
        
        st.write("**Fertilizer Recommendations:**")
        for rec in soil_data['recommendations']:
            st.write(rec)

    # 3. Irrigation Advisory
    status_text.text("💧 Calculating irrigation needs...")
    irrigation_data = irrigation_advisor.calculate_water_requirement(
        recommended_crop, area, temperature, humidity, rainfall, soil_moisture
    )
    progress_bar.progress(80)

    st.subheader("💧 Smart Irrigation Advisory")
    irr_col1, irr_col2 = st.columns(2)
    with irr_col1:
        st.write(f"**Crop:** {irrigation_data['crop']}")
        st.write(f"**Area:** {irrigation_data['area']} hectares")
        st.write(f"**Base Water Need:** {irrigation_data['base_requirement']} mm/day")
        st.write(f"**Current Soil Moisture:** {irrigation_data['soil_moisture']}%")
        st.write(f"**Recent Rainfall:** {irrigation_data['rainfall']} mm")
    
    with irr_col2:
        st.metric("Daily Water Requirement", f"{irrigation_data['daily_water_need']:.2f} mm/day")
        st.metric("Total Water Needed", f"{irrigation_data['total_water']:.2f} m³/day")
        if irrigation_data['urgency'] == "URGENT":
            st.error(f"⏰ Urgency: {irrigation_data['urgency']}")
        elif irrigation_data['urgency'] == "MODERATE":
            st.warning(f"⏰ Urgency: {irrigation_data['urgency']}")
        else:
            st.success(f"⏰ Urgency: {irrigation_data['urgency']}")
    
    st.write("**Irrigation Schedule:**")
    st.write(irrigation_data['schedule'])

    # 4. Weather Advisory
    status_text.text("🌦️ Generating weather advisory...")
    weather_data = weather_advisory.provide_advisory(temperature, humidity, rainfall, wind_speed)

    st.subheader("🌦️ Weather-Based Farming Advisory")
    weather_col1, weather_col2 = st.columns(2)
    with weather_col1:
        st.write(f"**Temperature:** {weather_data['temperature']}°C")
        st.write(f"**Humidity:** {weather_data['humidity']}%")
        st.write(f"**Rainfall:** {weather_data['rainfall']} mm")
        st.write(f"**Wind Speed:** {weather_data['wind_speed']} km/h")
    
    with weather_col2:
        st.write("**Recommendations:**")
        for advisory in weather_data['advisories']:
            st.write(f"• {advisory}")

    # 5. Yield Prediction
    status_text.text("📈 Predicting crop yield...")
    yield_per_hectare, total_yield = yield_predictor.predict_yield(
        recommended_crop, area, N, P, K, rainfall, temperature
    )
    progress_bar.progress(100)

    status_text.text("✅ Analysis complete!")

    # 6. Fertilizer Spraying Schedule
    status_text.text("🌱 Analyzing fertilizer spraying schedule...")
    fertilizer_data = fertilizer_advisor.get_spraying_schedule(
        recommended_crop, growth_stage, temperature, humidity, rainfall, soil_moisture, wind_speed
    )

    # 7. Disease Management (if symptoms reported)
    disease_data = None
    disease_predictions = None
    if disease_symptoms:
        status_text.text("🦠 Analyzing disease symptoms...")
        disease_data = disease_advisor.diagnose_and_treat(
            recommended_crop, disease_symptoms, temperature, humidity, rainfall, soil_moisture
        )
        
        # Get disease predictions for monitoring
        disease_predictions = disease_advisor.predict_disease_risks(
            recommended_crop, temperature, humidity, rainfall, soil_moisture, growth_stage
        )

    # 8. Monthly Crop Report
    status_text.text("📊 Generating monthly report...")
    monthly_data = monthly_report.generate_report(
        recommended_crop, current_month, area, yield_per_hectare, 
        soil_data, irrigation_data, weather_data, disease_data, disease_predictions
    )

    status_text.text("✅ All analysis complete!")

    # Summary
    st.header("📊 Summary Report")
    summary_col1, summary_col2, summary_col3 = st.columns(3)

    with summary_col1:
        st.metric("Best Crop", recommended_crop)
        st.metric("Soil Health Score", f"{soil_data['score']:.1f}/100")

    with summary_col2:
        st.metric("Daily Water Need", f"{irrigation_data['daily_water_need']:.2f} mm")
        st.metric("Expected Yield", f"{yield_per_hectare:.2f} t/ha")

    with summary_col3:
        st.metric("Total Production", f"{total_yield:.2f} tons")

    # 6. Fertilizer Spraying Advisory
    st.header("🌱 Fertilizer Spraying Advisory")
    fert_col1, fert_col2 = st.columns(2)
    
    with fert_col1:
        st.write(f"**Crop:** {fertilizer_data['crop']}")
        st.write(f"**Current Stage:** {fertilizer_data['current_stage']}")
        st.write(f"**Optimal Timing:** {fertilizer_data['timing']}")
    
    with fert_col2:
        st.write("**Best Spraying Times:**")
        for time in fertilizer_data['best_spraying_times']:
            st.write(f"• {time}")
        
        if fertilizer_data['weather_considerations']:
            st.write("**Weather Considerations:**")
            for consideration in fertilizer_data['weather_considerations']:
                st.write(f"• {consideration}")
    
    st.write("**Application Recommendations:**")
    for rec in fertilizer_data['recommendations']:
        st.write(f"• {rec}")

    # 7. Disease Management (if symptoms reported)
    if disease_data:
        st.header("🦠 Disease Management Advisory")

        st.write(f"**Crop:** {disease_data['crop']}")
        st.write(f"**Observed Symptoms:** {', '.join(disease_data['reported_symptoms'])}")

        st.subheader("🔍 Possible Diseases:")
        for disease in disease_data['possible_diseases']:
            st.write(f"**{disease['name']}** (Confidence: {disease['confidence']})")
            st.write("**Symptoms:**")
            for symptom in disease['symptoms']:
                st.write(f"• {symptom}")
            st.write("**Treatment:**")
            for treatment in disease['treatment']:
                st.write(f"• {treatment}")

            # Display specific sprays with quantities
            if 'sprays' in disease and disease['sprays']:
                st.write("**🧪 Recommended Sprays:**")
                spray_df = pd.DataFrame(disease['sprays'])
                st.dataframe(spray_df, use_container_width=True)

            st.write("---")

        st.subheader("🛡️ Prevention Measures:")
        for prevention in disease_data['prevention_measures']:
            st.write(f"• {prevention}")

    # 8. Disease Monitoring Predictions
    if disease_predictions:
        st.header("🔮 Disease Monitoring & Predictions")

        st.write(f"**Crop:** {disease_predictions['crop']}")
        st.write(f"**Current Growth Stage:** {disease_predictions['growth_stage']}")

        # Environmental conditions
        st.subheader("🌡️ Current Environmental Conditions:")
        env_col1, env_col2 = st.columns(2)
        with env_col1:
            st.write(f"**Temperature:** {disease_predictions['environmental_conditions']['temperature']}°C")
            st.write(f"**Humidity:** {disease_predictions['environmental_conditions']['humidity']}%")
        with env_col2:
            st.write(f"**Rainfall:** {disease_predictions['environmental_conditions']['rainfall']} mm")
            st.write(f"**Soil Moisture:** {disease_predictions['environmental_conditions']['soil_moisture']}%")

        # Predicted disease risks
        if disease_predictions['predicted_risks']:
            st.subheader("⚠️ Predicted Disease Risks:")

            risk_colors = {'High': '🔴', 'Medium': '🟡', 'Low': '🟢'}

            for risk in disease_predictions['predicted_risks']:
                risk_icon = risk_colors.get(risk['risk_level'], '⚪')
                st.write(f"{risk_icon} **{risk['disease']}** - Risk Level: **{risk['risk_level']}**")
                st.write(f"   Conditions Match: {risk['conditions_match']}/4 favorable factors")
                st.write("   ---")
        else:
            st.success("✅ **Low Disease Risk** - Current conditions are favorable")

        # Preventive advice
        if disease_predictions['preventive_advice']:
            st.subheader("🛡️ Preventive Measures:")
            for advice in disease_predictions['preventive_advice']:
                st.write(f"• {advice}")

        # Monitoring advice
        st.subheader("👁️ Monitoring Recommendations:")
        for advice in disease_predictions['monitoring_advice']:
            st.write(f"• {advice}")

        # Risk assessment summary
        high_risks = [r for r in disease_predictions['predicted_risks'] if r['risk_level'] == 'High']
        if high_risks:
            st.error(f"🚨 **High Risk Alert:** {len(high_risks)} disease(s) have high risk levels. Immediate preventive action recommended!")
        elif disease_predictions['predicted_risks']:
            st.warning(f"⚠️ **Medium Risk:** {len(disease_predictions['predicted_risks'])} disease(s) require monitoring")
        else:
            st.success("✅ **Low Risk:** Continue regular monitoring practices")

    # 8. Monthly Crop Report
    st.header("📊 Monthly Crop Report")
    
    report_col1, report_col2, report_col3 = st.columns(3)
    
    with report_col1:
        st.metric("Month", monthly_data['month'])
        st.metric("Growth Stage", monthly_data['current_growth_stage'])
        st.metric("Health Score", f"{monthly_data['health_score']:.1f}/100")
    
    with report_col2:
        st.write(f"**Health Status:** {monthly_data['health_color']} {monthly_data['health_status']}")
        st.write(f"**Area:** {monthly_data['area']} hectares")
        st.write(f"**Yield Projection:** {monthly_data['yield_projection']:.2f} t/ha")
    
    with report_col3:
        st.metric("Est. Value", f"₹{monthly_data['estimated_value']:.0f}")
        st.write(f"**Next Stage:** {monthly_data['next_month_stage']}")
    
    st.subheader("📋 Monthly Activities:")
    for activity in monthly_data['monthly_activities']:
        st.write(f"• {activity}")
    
    if monthly_data['risks_identified']:
        st.subheader("⚠️ Identified Risks:")
        for risk in monthly_data['risks_identified']:
            st.write(f"• {risk}")
    
    st.subheader("💡 Recommendations:")
    for rec in monthly_data['recommendations']:
        st.write(f"• {rec}")

    # Voice Output
    st.header("🔊 Voice Summary")
    summary_text = f"""
    Farming Analysis Summary:
    Recommended crop: {recommended_crop} with {confidence:.1f}% confidence.
    Soil health score: {soil_data['score']:.1f} out of 100, status: {soil_data['status']}.
    Daily water requirement: {irrigation_data['daily_water_need']:.2f} millimeters.
    Expected yield: {yield_per_hectare:.2f} tons per hectare.
    Total production: {total_yield:.2f} tons.
    
    Fertilizer spraying: For {fertilizer_data['current_stage']} stage, apply fertilizers {fertilizer_data['timing']}.
    Best spraying time: {fertilizer_data['best_spraying_times'][0]}.
    
    Monthly report: Crop health is {monthly_data['health_status']} with score {monthly_data['health_score']:.1f}.
    Current growth stage: {monthly_data['current_growth_stage']}.
    """
    
    if disease_data:
        summary_text += f" Disease analysis: {len(disease_data['possible_diseases'])} possible diseases identified. Please follow treatment recommendations."
    
    summary_text += " Thank you for using AI Farming Assistant. Happy farming!"
    
    try:
        # Translate and generate audio based on selected language
        if voice_language == "Telugu":
            try:
                translator = GoogleTranslator(source='en', target='te')
                translated_text = translator.translate(summary_text)
                lang = 'te'
            except Exception as e:
                st.warning(f"Translation to Telugu failed: {str(e)}. Using English.")
                translated_text = summary_text
                lang = 'en'
        else:
            translated_text = summary_text
            lang = 'en'
        
        # Generate audio
        tts = gTTS(text=translated_text, lang=lang, slow=False)
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp3') as tmp_file:
            tts.save(tmp_file.name)
            audio_file = tmp_file.name
        
        st.audio(audio_file, format='audio/mp3')
        st.write(f"🎵 Click play above to hear the voice summary in {voice_language}.")
        
    except Exception as e:
        st.error(f"Voice generation failed: {str(e)}. Please try again or use English.")
        st.write("The analysis results are still available above.")
    
    # Clean up the temp file after some time, but for now, leave it

    st.success("✨ Analysis complete! Happy farming! 🌾")

else:
    st.info("👈 Enter your farm parameters in the sidebar and click 'Analyze Farm Data' to get AI-powered farming recommendations!")

# Crop Suitability Check
if check_suitability:
    st.header(f"🌱 Crop Suitability Check: {check_crop}")
    
    # Get recommendation for comparison
    recommended_crop, confidence = crop_system.recommend_crop(
        N, P, K, temperature, humidity, ph, rainfall
    )
    
    # Get suitability score for the selected crop
    input_data = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
    input_scaled = crop_system.scaler.transform(input_data)
    probabilities = crop_system.model.predict_proba(input_scaled)[0]
    crop_names = crop_system.crop_names
    crop_index = crop_names.index(check_crop)
    suitability_score = probabilities[crop_index] * 100
    
    st.write(f"**Recommended Crop:** {recommended_crop} (Confidence: {confidence:.1f}%)")
    st.write(f"**Suitability Score for {check_crop}:** {suitability_score:.1f}%")
    
    if recommended_crop == check_crop:
        st.success(f"✅ {check_crop} is the BEST choice for your farm conditions!")
        st.write("This crop perfectly matches your soil, climate, and weather parameters.")
    elif suitability_score >= 70:
        st.info(f"🟢 {check_crop} is highly suitable for your conditions.")
        st.write("This crop would perform very well on your farm.")
    elif suitability_score >= 40:
        st.warning(f"🟡 {check_crop} is moderately suitable.")
        st.write(f"Consider {recommended_crop} as the primary choice, but {check_crop} could work with some adjustments.")
    else:
        st.error(f"🔴 {check_crop} is not suitable for your current conditions.")
        st.write(f"{recommended_crop} would be a much better choice for optimal yield.")
    
    # Additional analysis
    soil_data = soil_analyzer.analyze_soil(N, P, K, ph)
    irrigation_data = irrigation_advisor.calculate_water_requirement(
        check_crop, area, temperature, humidity, rainfall, soil_moisture
    )
    
    st.subheader("📊 Quick Analysis for Selected Crop")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Soil Health Score", f"{soil_data['score']:.1f}/100")
        st.metric("Daily Water Need", f"{irrigation_data['daily_water_need']:.2f} mm")
    with col2:
        yield_per_hectare, _ = yield_predictor.predict_yield(
            check_crop, area, N, P, K, rainfall, temperature
        )
        st.metric("Expected Yield", f"{yield_per_hectare:.2f} t/ha")
        st.metric("Suitability Rating", f"{suitability_score:.1f}%")

# Footer
st.markdown("---")
st.markdown("Built with ❤️ using Streamlit and Machine Learning")
st.markdown(f"Contact: {email}")