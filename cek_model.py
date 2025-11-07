import google.generativeai as genai

genai.configure(api_key="AIzaSyCYuKP9ZNuJKOIKT_NLBA1ZI7xe3xM1Thk")

for m in genai.list_models():
    print(m.name)
