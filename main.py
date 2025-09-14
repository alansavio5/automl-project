import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from utils import utils_main

def get_input():
    uploaded_file = st.file_uploader("", type=['csv'])

    if uploaded_file is not None:
        st.session_state.df = pd.read_csv(uploaded_file)
        st.dataframe(st.session_state.df, use_container_width=True)
        st.session_state.target = st.selectbox("",["---","None"]+list(st.session_state.df.columns))
        st.session_state.task = None

        if st.session_state.target == "---":
            st.write("Select the target column to predict (**None** for clustering)")
        else:
            if st.session_state.target == "None":
                st.session_state.task = "clustering"

            else:
                if st.session_state.df[st.session_state.target].nunique() > 20:
                    st.session_state.task = "regression"
                else:
                    st.session_state.task = "classification"
            st.write(f"Machine is ready for **{st.session_state.task.upper()}**")
        
        return st.session_state.df, st.session_state.target, st.session_state.task

    else:
        st.write("Upload your CSV file")
        return None, None, None
    
def predict_result(df,task,target):
    if st.button("Click here to predict"):
        with st.spinner("Training models please wait"):
            result = utils_main(df,task,target)
        st.success("Prediction complete")
        st.session_state["result"] = result
    
    if "result" in st.session_state:
        st.button("Click here to see the results")
        result_df = pd.DataFrame([st.session_state["result"]])
        st.write("Prediction results")
        st.dataframe(result_df)

    return

def main():
    df, target, task = get_input()
    if df is not None and task is not None:
        predict_result(df,task,target)

if __name__ == "__main__":
    main()