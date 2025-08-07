import streamlit as st
import pickle
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from datetime import datetime

# Load the machine learning model
model = pickle.load(open("heart_disease_model.pkl", "rb"))

# Set page configuration
st.set_page_config(
    page_title="HeartGuard Smart Safe Heart Disease Prediction System",
    page_icon="❤",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Simple CSS for styling
st.markdown(
    """
    <style>
    .title-text {
        color: #FF4B4B;
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 1rem;
    }
    
    .prediction-positive {
        background-color: #28a745;
        color: white;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        margin: 1rem 0;
    }
    
    .prediction-negative {
        background-color: #dc3545;
        color: white;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        margin: 1rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Page header
st.markdown("<h1 class='title-text'>❤ HeartGuard Smart Safe Heart Disease Prediction System</h1>", unsafe_allow_html=True)
st.markdown("#### Heart Disease Prediction & Analysis Tool")

# Create a two-column layout
col1, col2 = st.columns([1, 2])

# Sidebar with navigation
with st.sidebar:
    st.header("🏥 HeartGuard Smart Safe")
    
    # Navigation menu
    nav_option = st.radio(
        "Navigation",
        ["🔍 Prediction", "📊 Statistics", "ℹ About", "❓ FAQ"]
    )
    
    st.markdown("---")
    
    # Add a "Did you know?" section
    st.markdown("### 💡 Did you know?")
    facts = [
        "Heart disease is the leading cause of death globally.",
        "Regular exercise can reduce heart disease risk by up to 35%.",
        "Managing stress is crucial for heart health.",
        "Smoking increases the risk of heart disease by 2-4 times.",
        "A heart-healthy diet can prevent 80% of premature heart disease."
    ]
    st.info(facts[datetime.now().day % len(facts)])

# Main content based on navigation
if nav_option == "🔍 Prediction":
    # Left column for inputs
    with col1:
        st.subheader("📝 Patient Information")
        
        # Add tabs for different input categories
        input_tabs = st.tabs(["📊 Demographics", "❤ Cardiac", "🩸 Blood"])
        
        with input_tabs[0]:
            age = st.slider("Age", 18, 100, 30, help="Enter your age in years.")
            sex = st.radio("Sex", ["Male", "Female"], horizontal=True, help="Select your gender.")
            height = st.number_input("Height (cm)", min_value=100, max_value=250, value=170)
            weight = st.number_input("Weight (kg)", min_value=30, max_value=200, value=70)
            
            # Calculate BMI
            bmi = weight / ((height/100) ** 2)
            
            # Display BMI with color coding
            bmi_color = "#28a745" if 18.5 <= bmi <= 24.9 else "#dc3545"
            st.markdown(f"""
                <div style="background-color: #f8f9fa; padding: 10px; border-radius: 5px;">
                    <p style="margin-bottom: 5px;">BMI (Body Mass Index):</p>
                    <p style="font-size: 1.2rem; font-weight: bold; color: {bmi_color};">{bmi:.1f}</p>
                </div>
            """, unsafe_allow_html=True)
        
        with input_tabs[1]:
            cp = st.selectbox(
                "Chest Pain Type", 
                [
                    "0 - Typical Angina",
                    "1 - Atypical Angina",
                    "2 - Non-anginal Pain",
                    "3 - Asymptomatic"
                ],
                help="Type of chest pain experienced."
            )
            cp = int(cp[0])
            
            trestbps = st.slider("Resting Blood Pressure (mm Hg)", 90, 200, 120, help="Resting blood pressure in mm Hg.")
            
            restecg = st.selectbox(
                "Resting Electrocardiographic Results", 
                [
                    "0 - Normal",
                    "1 - ST-T Wave Abnormality",
                    "2 - Left Ventricular Hypertrophy"
                ],
                help="Resting electrocardiographic results."
            )
            restecg = int(restecg[0])
            
            thalach = st.slider("Maximum Heart Rate Achieved", 60, 220, 150, help="Maximum heart rate achieved during exercise.")
            
            exang = st.radio(
                "Exercise-Induced Angina", 
                ["0 - No", "1 - Yes"], 
                horizontal=True,
                help="Exercise-induced angina (chest pain)."
            )
            exang = int(exang[0])
            
            oldpeak = st.slider("ST Depression Induced by Exercise", 0.0, 6.0, 1.0, 0.1, help="ST depression induced by exercise relative to rest.")
            
            slope = st.selectbox(
                "Slope of the Peak Exercise ST Segment", 
                [
                    "0 - Upsloping",
                    "1 - Flat",
                    "2 - Downsloping"
                ],
                help="Slope of the peak exercise ST segment."
            )
            slope = int(slope[0])
        
        with input_tabs[2]:
            chol = st.slider("Cholesterol Level (mg/dl)", 100, 500, 200, help="Serum cholesterol level in mg/dl.")
            
            # Add visual indicator for cholesterol levels
            if chol < 200:
                chol_status = "Optimal"
                chol_color = "#28a745"
            elif chol < 240:
                chol_status = "Borderline High"
                chol_color = "#ffc107"
            else:
                chol_status = "High"
                chol_color = "#dc3545"
                
            st.markdown(f"""
                <div style="background-color: {chol_color}20; padding: 5px; border-radius: 5px;">
                    <p style="color: {chol_color}; font-weight: bold; margin: 0;">Status: {chol_status}</p>
                </div>
            """, unsafe_allow_html=True)
            
            fbs = st.radio(
                "Fasting Blood Sugar > 120 mg/dl", 
                ["0 - No", "1 - Yes"], 
                horizontal=True,
                help="Fasting blood sugar level (1 = true; 0 = false)."
            )
            fbs = int(fbs[0])
            
            ca = st.selectbox(
                "Number of Major Vessels Colored by Fluoroscopy", 
                [0, 1, 2, 3],
                help="Number of major vessels colored by fluoroscopy."
            )
            
            thal = st.selectbox(
                "Thalassemia", 
                [
                    "0 - Normal",
                    "1 - Fixed Defect",
                    "2 - Reversible Defect",
                    "3 - Unknown"
                ],
                help="Thalassemia type."
            )
            thal = int(thal[0])
            
        # Add predict button
        predict_button = st.button("❤ Analyze Heart Health")

    # Right column for results and visualizations
    with col2:
        # Before prediction, show a welcome message
        if not predict_button:
            st.subheader("Welcome to HeartGuard Smart Safe Heart Disease Prediction System")
            
            # Display key metrics explanation
            st.markdown("### 📈 Key Health Indicators")
            metric_cols = st.columns(4)
            
            with metric_cols[0]:
                st.markdown("#### ♥ Chest Pain")
                st.caption("Indicates heart attack risk")
                
            with metric_cols[1]:
                st.markdown("#### 🩸 Blood Pressure")
                st.caption("Keep below 120/80 mmHg")
                
            with metric_cols[2]:
                st.markdown("#### 💓 Heart Rate")
                st.caption("Normal: 60-100 bpm")
                
            with metric_cols[3]:
                st.markdown("#### 📊 Cholesterol")
                st.caption("Aim for under 200 mg/dL")
            
            # User guide
            st.markdown("### 🔍 How It Works")
            st.markdown("""
                1. *Enter your health metrics* in the left panel
                2. *Click 'Analyze Heart Health'* to get your results
                3. *Review your personalized report* with risk assessment and recommendations
            """)
            
            # Disclaimer
            st.info("⚠ *Disclaimer*: This tool provides estimates based on statistical models and is for educational purposes only. Always consult with a healthcare professional for medical advice.")
        
        # Process prediction when button is clicked
        else:
            # Preprocess inputs
            sex_numeric = 1 if sex == "Male" else 0
            input_data = np.array([age, sex_numeric, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]).reshape(1, -1)
            
            # Make prediction
            prediction = model.predict(input_data)
            prediction_proba = model.predict_proba(input_data) if hasattr(model, "predict_proba") else [[0.5, 0.5]]
            risk_percentage = round(prediction_proba[0][1] * 100, 1)
            
            # Display prediction with enhanced visuals
            if prediction[0] == 1:
                st.markdown("""
                    <div class="prediction-negative">
                        <h2>🚨 Heart Disease Risk Detected</h2>
                        <p>Our model has detected potential risk factors in your profile.</p>
                    </div>
                """, unsafe_allow_html=True)
                
                # Risk gauge visualization
                fig = go.Figure(go.Indicator(
                    mode = "gauge+number",
                    value = risk_percentage,
                    title = {'text': "Risk Level"},
                    gauge = {
                        'axis': {'range': [0, 100]},
                        'bar': {'color': "rgba(255,0,0,0.5)"},
                        'steps': [
                            {'range': [0, 30], 'color': "#5cb85c"},
                            {'range': [30, 70], 'color': "#f0ad4e"},
                            {'range': [70, 100], 'color': "#d9534f"}
                        ],
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': risk_percentage
                        }
                    }
                ))
                
                fig.update_layout(height=300)
                st.plotly_chart(fig, use_container_width=True)
                
                # Action plan with detailed recommendations
                st.subheader("🏥 Your Personalized Action Plan")
                
                # Create tabs for different recommendation categories
                action_tabs = st.tabs(["🩺 Medical", "🥗 Diet", "🏃‍♂ Exercise", "🧘‍♀ Lifestyle"])
                
                with action_tabs[0]:
                    st.markdown("""
                        #### Medical Recommendations
                        
                        1. *Schedule a cardiologist appointment* within the next 2 weeks
                        2. *Request these tests*:
                           - Comprehensive lipid panel
                           - Exercise stress test
                           - Echocardiogram
                        3. *Discuss medication options* that may help manage your risk factors
                        4. *Set up regular monitoring* of blood pressure, cholesterol, and blood sugar
                    """)
                    
                    # Emergency information box
                    st.warning("""
                        *Know the warning signs of a heart attack:*
                        - Chest pain or discomfort
                        - Pain in arms, back, neck, jaw or stomach
                        - Shortness of breath
                        - Cold sweat, nausea, or lightheadedness
                        
                        *If you experience these symptoms, call emergency services immediately!*
                    """)
                
                with action_tabs[1]:
                    st.markdown("""
                        #### Dietary Recommendations
                        
                        1. *Follow a heart-healthy eating plan*:
                           - Mediterranean or DASH diet approaches
                           - Increase intake of fruits, vegetables, and whole grains
                           - Choose lean proteins (fish, poultry, beans)
                           - Limit red meat to once a week or less
                        
                        2. *Reduce sodium intake* to less than 2,300mg daily
                        
                        3. *Limit added sugars* to less than 25g daily for women, 36g for men
                        
                        4. *Choose healthy fats*:
                           - Olive oil, avocados, nuts, and seeds
                           - Avoid trans fats completely
                           - Limit saturated fats to less than 10% of daily calories
                    """)
                
                with action_tabs[2]:
                    st.markdown("""
                        #### Exercise Recommendations
                        
                        > ⚠ *Important*: Get medical clearance before starting any exercise program.
                        
                        1. *Aim for 150 minutes of moderate activity weekly*:
                           - 30 minutes daily, 5 days per week
                           - Can be divided into 10-minute sessions
                        
                        2. *Cardio exercises* (with medical approval):
                           - Brisk walking
                           - Swimming
                           - Cycling
                           - Low-impact aerobics
                        
                        3. *Strength training* 2-3 times weekly:
                           - Start with light weights or resistance bands
                           - Focus on all major muscle groups
                    """)
                
                with action_tabs[3]:
                    st.markdown("""
                        #### Lifestyle Recommendations
                        
                        1. *Stress management*:
                           - Practice meditation, deep breathing, or mindfulness daily
                           - Consider joining a stress management program
                           - Adequate sleep (7-8 hours nightly)
                        
                        2. *Quit smoking*:
                           - If you smoke, make quitting your top priority
                           - Ask your doctor about cessation programs and aids
                        
                        3. *Limit alcohol*:
                           - No more than 1 drink daily for women, 2 for men
                           - Consider eliminating alcohol completely
                    """)
                
            else:
                # Healthy prediction
                # Healthy prediction
                st.markdown("""
                    <div class="prediction-positive">
                        <h2>🎉 Low Heart Disease Risk</h2>
                        <p>Great job! Your profile shows a lower risk for heart disease.</p>
                    </div>
                """, unsafe_allow_html=True)
                
                # Risk gauge visualization (for low risk)
                fig = go.Figure(go.Indicator(
                    mode = "gauge+number",
                    value = risk_percentage,
                    title = {'text': "Risk Level"},
                    gauge = {
                        'axis': {'range': [0, 100]},
                        'bar': {'color': "rgba(0,128,0,0.5)"},
                        'steps': [
                            {'range': [0, 30], 'color': "#5cb85c"},
                            {'range': [30, 70], 'color': "#f0ad4e"},
                            {'range': [70, 100], 'color': "#d9534f"}
                        ],
                        'threshold': {
                            'line': {'color': "green", 'width': 4},
                            'thickness': 0.75,
                            'value': risk_percentage
                        }
                    }
                ))
                
                fig.update_layout(height=300)
                st.plotly_chart(fig, use_container_width=True)
                
                # Preventive recommendations
                st.subheader("🛡 Maintaining Your Heart Health")
                
                # Create tabs for different recommendation categories
                health_tabs = st.tabs(["🥗 Nutrition", "🏃‍♂ Fitness", "🧘‍♀ Wellness"])
                
                with health_tabs[0]:
                    st.markdown("""
                        #### Optimal Nutrition for Heart Health
                        
                        1. *Mediterranean diet principles*:
                           - Emphasize plant foods (fruits, vegetables, whole grains)
                           - Use olive oil as your primary fat
                           - Include fish and seafood 2+ times weekly
                           - Limit red meat to a few times monthly
                        
                        2. *Heart-healthy superfoods*:
                           - Berries (rich in heart-healthy antioxidants)
                           - Fatty fish like salmon (omega-3 fatty acids)
                           - Nuts and seeds (healthy fats and fiber)
                           - Oats (soluble fiber that lowers cholesterol)
                           - Leafy greens (vitamins, minerals, and antioxidants)
                    """)
                
                with health_tabs[1]:
                    st.markdown("""
                        #### Fitness for Optimal Heart Health
                        
                        1. *Recommended activity levels*:
                           - 150-300 minutes of moderate activity weekly
                           - Or 75-150 minutes of vigorous activity weekly
                           - Muscle-strengthening activities 2+ days weekly
                        
                        2. *Types of beneficial exercise*:
                           - Aerobic activities (walking, swimming, cycling)
                           - Resistance training (weights, bands, body weight)
                           - Flexibility exercises (stretching, yoga)
                           - Balance activities (tai chi, stability exercises)
                    """)
                
                with health_tabs[2]:
                    st.markdown("""
                        #### Wellness Practices for Heart Health
                        
                        1. *Stress management techniques*:
                           - Mindfulness meditation (10-20 minutes daily)
                           - Deep breathing exercises
                           - Progressive muscle relaxation
                           - Spending time in nature
                           - Creative activities (art, music, writing)
                        
                        2. *Sleep optimization*:
                           - Aim for 7-8 hours nightly
                           - Maintain consistent sleep-wake times
                           - Create a relaxing bedtime routine
                           - Keep your bedroom cool, dark, and quiet
                           - Limit screen time before bed
                    """)
            
            # Compare to population averages
            st.subheader("📊 How You Compare")
            
            # Create comparison charts
            comparison_data = pd.DataFrame({
                'Category': ['Blood Pressure', 'Cholesterol', 'Heart Rate', 'Risk Score'],
                'Your Value': [trestbps, chol, thalach, risk_percentage],
                'Population Average': [120, 190, 160, 15]
            })
            
            fig = px.bar(
                comparison_data, 
                x='Category', 
                y=['Your Value', 'Population Average'],
                barmode='group',
                color_discrete_sequence=['#FF4B4B', '#4B4BFF'],
                title='Your Health Metrics vs. Population Average'
            )
            
            fig.update_layout(
                xaxis_title='',
                yaxis_title='Value',
                legend_title='',
                height=400
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Show detailed input analysis
            st.subheader("🔍 Health Factors Analysis")
            
            # Create a radar chart to visualize health factors
            categories = ['Age', 'Blood Pressure', 'Cholesterol', 'Heart Rate', 'ST Depression']
            
            # Normalize values for radar chart
            age_norm = age / 100
            bp_norm = trestbps / 200
            chol_norm = chol / 500
            hr_norm = thalach / 220
            st_norm = oldpeak / 6
            
            fig = go.Figure()
            
            fig.add_trace(go.Scatterpolar(
                r=[age_norm, bp_norm, chol_norm, hr_norm, st_norm],
                theta=categories,
                fill='toself',
                name='Your Values',
                line_color='#FF4B4B'
            ))
            
            # Add ideal values
            fig.add_trace(go.Scatterpolar(
                r=[0.4, 0.6, 0.4, 0.7, 0.1],
                theta=categories,
                fill='toself',
                name='Ideal Range',
                line_color='#4B4BFF'
            ))
            
            fig.update_layout(
                polar=dict(
                    radialaxis=dict(
                        visible=True,
                        range=[0, 1]
                    )),
                showlegend=True,
                title='Health Factors Analysis'
            )
            
            st.plotly_chart(fig, use_container_width=True)

elif nav_option == "📊 Statistics":
    st.header("Heart Disease Statistics")
    
    # Create sample data for demonstration
    age_data = pd.DataFrame({
        'Age Group': ['30-40', '40-50', '50-60', '60-70', '70+'],
        'Risk Percentage': [5, 15, 30, 45, 60]
    })
    
    gender_data = pd.DataFrame({
        'Gender': ['Male', 'Female'],
        'Risk Percentage': [25, 20]
    })
    
    factor_impact = pd.DataFrame({
        'Factor': ['Smoking', 'High BP', 'High Cholesterol', 'Diabetes', 'Obesity', 'Inactivity'],
        'Impact Score': [8.5, 7.8, 7.5, 6.9, 5.8, 5.2]
    })
    
    # Charts
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Risk by Age Group")
        fig = px.bar(
            age_data, 
            x='Age Group', 
            y='Risk Percentage',
            color='Risk Percentage',
            color_continuous_scale=['green', 'yellow', 'red'],
            text='Risk Percentage'
        )
        fig.update_traces(texttemplate='%{text}%', textposition='outside')
        st.plotly_chart(fig, use_container_width=True)
        
        st.subheader("Factor Impact on Heart Disease")
        fig = px.bar(
            factor_impact.sort_values('Impact Score', ascending=False), 
            x='Factor', 
            y='Impact Score',
            color='Impact Score',
            color_continuous_scale=['blue', 'purple', 'red'],
            text='Impact Score'
        )
        fig.update_traces(texttemplate='%{text:.1f}', textposition='outside')
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Risk by Gender")
        fig = px.pie(
            gender_data, 
            values='Risk Percentage', 
            names='Gender',
            color='Gender',
            color_discrete_map={'Male': '#FF6B6B', 'Female': '#6B6BFF'},
            hole=0.4
        )
        st.plotly_chart(fig, use_container_width=True)
        
        st.subheader("Global Heart Disease Trends")
        # Sample time series data
        years = list(range(2000, 2025))
        cases = [320, 340, 355, 370, 390, 410, 425, 440, 455, 470, 
                 485, 495, 510, 520, 530, 520, 510, 505, 500, 495, 
                 490, 485, 480, 475, 470]
        
        trend_data = pd.DataFrame({
            'Year': years,
            'Cases (millions)': cases
        })
        
        fig = px.line(
            trend_data, 
            x='Year', 
            y='Cases (millions)',
            markers=True,
            line_shape='spline'
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Add prevention statistics
    st.subheader("Impact of Prevention Measures")
    prevention_data = pd.DataFrame({
        'Measure': ['Regular Exercise', 'Healthy Diet', 'Quit Smoking', 'Limit Alcohol', 'Stress Management', 'Regular Checkups'],
        'Risk Reduction (%)': [35, 30, 50, 15, 20, 25]
    })
    
    fig = px.bar(
        prevention_data.sort_values('Risk Reduction (%)', ascending=False),
        x='Measure',
        y='Risk Reduction (%)',
        color='Risk Reduction (%)',
        color_continuous_scale=['green', 'limegreen', 'forestgreen'],
        text='Risk Reduction (%)'
    )
    fig.update_traces(texttemplate='%{text}%', textposition='outside')
    st.plotly_chart(fig, use_container_width=True)

elif nav_option == "ℹ About":
    st.header("About HeartGuard Smart Safe Disease Prediction System")
    
    st.markdown("""
        ### Our Mission
        
        HeartGuard Smart Safe Disease Prediction System is dedicated to making heart health accessible and understandable for everyone. 
        Our mission is to empower individuals with knowledge about their cardiovascular risk factors 
        and provide actionable recommendations for a heart-healthy lifestyle.

        ### How It Works

        Our prediction system uses a machine learning model trained on the Cleveland Heart Disease dataset. 
        The model analyzes various health parameters to estimate the likelihood of heart disease. 
        The system then provides personalized recommendations based on your specific risk factors.

        ### Data Privacy

        We take your privacy seriously. All data entered is processed locally and not stored on our servers. 
        You can use this tool with confidence knowing your health information remains private.
    """)
    
    # Display features in columns
    st.subheader("Key Features")
    feature_cols = st.columns(3)
    
    with feature_cols[0]:
        st.markdown("#### 🔍 Risk Assessment")
        st.markdown("Advanced algorithm to predict heart disease risk")
    
    with feature_cols[1]:
        st.markdown("#### 📋 Personalized Plans")
        st.markdown("Custom recommendations based on your health profile")
    
    with feature_cols[2]:
        st.markdown("#### 📊 Visual Analytics")
        st.markdown("Interactive charts to understand your heart health metrics")

elif nav_option == "❓ FAQ":
    st.header("Frequently Asked Questions")
    
    with st.expander("What is HeartGuard Smart Safe Disease Prediction System?"):
        st.markdown("""
            HeartGuard Smart Safe Disease Prediction System is a heart health assessment tool that uses machine learning to estimate your risk of heart disease 
            based on various health parameters. It provides personalized recommendations to help you maintain or improve your heart health.
        """)
    
    with st.expander("How accurate is the prediction?"):
        st.markdown("""
            The prediction is based on a machine learning model trained on clinical data. While it provides a good estimate, 
            it is not a substitute for professional medical advice. Always consult with a healthcare provider for proper diagnosis and treatment.
        """)
    
    with st.expander("Is my data secure?"):
        st.markdown("""
            Yes, your data is processed locally and not stored on our servers. We do not collect or retain any personal health information.
        """)
    
    with st.expander("What should I do if I get a high-risk result?"):
        st.markdown("""
            If you receive a high-risk result, we recommend scheduling an appointment with your healthcare provider for a comprehensive evaluation. 
            The tool provides recommendations that may help reduce your risk, but professional medical guidance is essential.
        """)
    
    with st.expander("Can I use this tool instead of seeing a doctor?"):
        st.markdown("""
            No, this tool is for educational purposes only and should not replace professional medical advice, diagnosis, or treatment. 
            Always consult with a qualified healthcare provider regarding any health concerns.
        """)

# Add a simple footer
st.markdown("---")
st.markdown("© 2025 HeartGuard Smart Safe | For educational purposes only")