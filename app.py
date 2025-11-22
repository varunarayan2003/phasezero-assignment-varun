# app.py
import os
import streamlit as st
from utils import process_video_url

st.set_page_config(page_title='PhaseZero — Video Communication Insights', layout='centered')
st.title('Video Communication Insights')

st.markdown('Upload a public video URL (YouTube, Loom, direct MP4). The backend will extract audio, transcribe, and evaluate clarity + topic.')

video_url = st.text_input('Public video URL (YouTube / Loom / direct mp4)')
use_local_whisper = st.checkbox('Use local whisper (if installed) instead of OpenAI API', value=False)

if st.button('Analyze'):
    if not video_url:
        st.error('Please provide a public video URL.')
    else:
        with st.spinner('Processing — extracting audio and transcribing...'):
            try:
                result = process_video_url(video_url, use_local_whisper=use_local_whisper)
            except Exception as e:
                st.exception(e)
                st.stop()

        st.success('Done')
        st.subheader('Results')
        st.metric('Clarity Score (0-100%)', f"{result['clarity_score']:.1f}%")
        st.write('**Communication Focus**')
        st.info(result['communication_focus'])

        st.write('**Transcript (first 1000 chars)**')
        st.text(result['transcript'][:1000] + ('' if len(result['transcript'])<=1000 else '\n...'))

        if result.get('notes'):
            st.write('**Notes**')
            st.write(result['notes'])

        st.markdown('---')
        st.write('If you want the full transcript or a ZIP with audio, run the repo locally or check the GitHub link in the README.')
