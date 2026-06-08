import fitz

pdf_path = "../data/SID/ParagParikh_FlexiCap_SID.pdf"

doc = fitz.open(pdf_path)

full_text = ""

for page in doc:
    full_text += page.get_text()

with open("sid_text.txt", "w", encoding="utf-8") as f:
    f.write(full_text)

print("Text saved successfully!")
print("Characters extracted:", len(full_text))