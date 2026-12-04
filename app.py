"""Simple Streamlit UI for interactive ANN inference."""
import streamlit as st
from inference import FEATURES, METADATA, predict_features

st.set_page_config(page_title='Student Performance Predictor', page_icon='🎓', layout='centered')
st.title('AI-Based Student Performance Risk Predictor')
st.caption('Educational demo only — do not use as the sole basis for decisions about a student.')
st.write('Enter the numeric features used during training. The model accepts values outside the observed dataset range, but flags them.')

with st.form('student_features'):
    values = {}
    left, right = st.columns(2)
    for i, name in enumerate(FEATURES):
        bounds = METADATA['feature_bounds'][name]
        step = 1.0 if name in {'age', 'failed_subjects'} else 0.1
        column = left if i % 2 == 0 else right
        label = name.replace('_', ' ').title()
        values[name] = column.number_input(
            label, min_value=float(bounds['min']), max_value=float(bounds['max']),
            value=float(bounds['median']), step=step, key=name,
            help=f"Observed range in this dataset: {bounds['min']:g}–{bounds['max']:g}"
        )
    submitted = st.form_submit_button('Predict performance', type='primary')

if submitted:
    result = predict_features(values)
    st.subheader(f"Predicted category: {result['predicted_category']}")
    st.metric('Model confidence (uncalibrated)', f"{result['confidence']:.1%}")
    st.write('Class probabilities')
    for label, probability in result['probabilities'].items():
        st.write(f'{label}: {probability:.1%}')
        st.progress(probability)
    if result['out_of_dataset_range_features']:
        st.warning('Outside the supplied dataset ranges: ' + ', '.join(result['out_of_dataset_range_features']))
    st.caption(result['confidence_note'])
