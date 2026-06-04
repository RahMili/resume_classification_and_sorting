import streamlit as st
import requests
import os

st.title("Resume Ranking Service")

# Populate job description options from data directory
job_files = [f for f in os.listdir('data') if f.startswith('job_description_')]
job_options = [os.path.splitext(f)[0].replace('job_description_', '') for f in job_files]
selected_job = st.selectbox('Select Job Description', job_options)

uploaded_files = st.file_uploader('Upload Resumes (PDF or DOCX)', type=['pdf', 'docx'], accept_multiple_files=True)

if st.button('Rank'):
    if not selected_job:
        st.error('Please select a job description')
    elif not uploaded_files:
        st.error('Please upload at least one resume')
    else:
        # Prepare multipart form data
        files = []
        for uf in uploaded_files:
            files.append(('resumes', (uf.name, uf.read(), uf.type)))
        data = {'job_id': selected_job}
        try:
            response = requests.post('http://localhost:8000/rank', data=data, files=files, timeout=10)
            if response.status_code == 200:
                rankings = response.json()
                if rankings:
                    st.success('Ranking results:')
                    for item in rankings:
                        st.write(f"{item['filename']}: {item['score']:.2f}")
                else:
                    st.info('No resumes were ranked')
            else:
                st.error(f"Error {response.status_code}: {response.text}")
        except Exception as e:
            st.error(f"Request failed: {e}")
