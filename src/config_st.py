import streamlit as st

def setup_streamlit_config(page_title="SERM Labs", page_icon="🔬", layout="wide"):

    # MARK: st config
    st.set_page_config(
        page_title=page_title,
        page_icon=page_icon,
        layout=layout # wide, centered

    )
    st.markdown("""
        <style>
        [data-testid=stSidebarUserContent] [data-testid=stExpanderDetails]:nth-of-type(1) [data-testid=stVerticalBlock]{
            gap: 0.15rem;
        }
        [data-testid=stExpanderDetails]:nth-of-type(1) [data-testid=stVerticalBlock]{
            gap: 0.5rem;
        }
        [data-testid=stExpanderDetails]:nth-of-type(1){
            padding: 0.75rem;
        }
        [data-testid=stMainBlockContainer]:nth-of-type(1){
            padding-left: 1rem;
            padding-right: 1rem;
        }
        
        
        .stAppDeployButton {
            display: none !important;
        }


        [data-testid=stHeader] {
            background: transparent !important;
            # opacity: 0.5;
            pointer-events: none;
        }
                
        [data-testid=stToolbar] {
            pointer-events: none;
        }

        [data-testid=stToolbar] > div {
            pointer-events: none !important;
        }

        [data-testid=stToolbar] > div * {
            pointer-events: auto;
        }
                


        .st-emotion-cache-zy6yx3 {
            padding-top: 0;
        }




        </style>
        """,
        unsafe_allow_html=True
    )