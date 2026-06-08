import fitz

pdf_path = "../data/KIM/ParagParikh_FlexiCap_KIM.pdf"

doc = fitz.open(pdf_path)

text = ""

for page in doc:
    text += page.get_text()

with open(
    "kim_text.txt",
    "w",
    encoding="utf-8"
) as f:
    f.write(text)

print("Number of pages:", len(doc))
print("Characters extracted:", len(text))