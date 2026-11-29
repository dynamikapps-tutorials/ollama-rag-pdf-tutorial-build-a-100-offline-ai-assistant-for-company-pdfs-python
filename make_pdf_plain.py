from reportlab.pdfgen import canvas

def make_pdf():
    c = canvas.Canvas("sample.pdf")
    for i in range(1,4):
        text = f"Sample document page {i} \u2014 this is an example line for page {i}."
        c.setFont("Helvetica", 12)
        c.drawString(72, 720, text)
        c.showPage()
    c.save()

if __name__ == "__main__":
    make_pdf()
