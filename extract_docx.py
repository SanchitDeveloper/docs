import docx
import json

doc = docx.Document('/vercel/sandbox/uploads/Cover-Letter-project-plan.docx')
full_text = []

for para in doc.paragraphs:
    if para.text.strip():
        full_text.append(para.text.strip())

# Save to JSON for easy reading
with open('/vercel/sandbox/project_requirements.json', 'w') as f:
    json.dump(full_text, f, indent=2)

# Also save as plain text
with open('/vercel/sandbox/project_requirements.txt', 'w') as f:
    f.write('\n\n'.join(full_text))

print(f"Extracted {len(full_text)} paragraphs")
print("\n" + "="*80)
print('\n\n'.join(full_text))
