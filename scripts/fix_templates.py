import glob, re

for f in glob.glob('d:/joki_malik/ai_image_detector/ai_image_detector/templates/reports/*.html'):
    with open(f, 'r', encoding='utf-8') as file:
        content = file.read()
    
    # 1. Fix the stray `r`n
    content = content.replace('</a>`r`n        <button', '</a>\n        <button')
    
    # 2. Fix the layout by wrapping the buttons
    # Pattern: <h2>...</h2>\s*<a href...</a>\s*<button...</button>
    pattern = re.compile(r'(<h2>.*?</h2>)\s*(<a href=\"\{\{\s*url_for\(\'dashboard\.dashboard\'\)\s*\}\}\"\s*class=\"btn-primary\">Back to Dashboard</a>)\s*(<button onclick=\"window\.print\(\)\"\s*class=\"btn-primary\"\s*style=\"margin-left:\s*1rem;\s*background:\s*var\(--success\);\">(?:Print Report \(PDF\)|Print Report)</button>)', re.DOTALL)
    
    def repl(m):
        return f'{m.group(1)}\n        <div style="display: flex; gap: 1rem;">\n            {m.group(2)}\n            {m.group(3)}\n        </div>'
        
    new_content = pattern.sub(repl, content)
    
    with open(f, 'w', encoding='utf-8') as file:
        file.write(new_content)
    print(f'Fixed {f}')
