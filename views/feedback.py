import streamlit as st


# ================== 页面：用户反馈 ==================
def render_feedback_page():
    st.title("用户反馈")
    st.write("感谢您使用本系统。您的反馈将帮助我们改进体验。")

    with st.form("feedback_form"):
        satisfaction = st.slider("整体满意度（1-5 分）", 1, 5, 4)
        ease = st.radio("操作是否容易？", ["很容易", "一般", "有点难", "非常难"], horizontal=True)
        clarity = st.radio("结果解释是否清楚？", ["很清楚", "一般", "不太清楚", "完全看不懂"], horizontal=True)
        comment = st.text_area("其他建议或遇到的问题（可选）")
        submitted = st.form_submit_button("提交反馈")

    if submitted:
        st.success("✅ 感谢您的反馈！我们已记录以下内容：")
        st.markdown(f"- 整体满意度：{satisfaction} 分")
        st.markdown(f"- 操作容易度：{ease}")
        st.markdown(f"- 结果解释清楚度：{clarity}")
        if comment:
            st.markdown(f"- 其他建议：{comment}")
        st.info("ℹ️ 本次为演示环境，反馈内容仅显示在页面上，未写入数据库。")
