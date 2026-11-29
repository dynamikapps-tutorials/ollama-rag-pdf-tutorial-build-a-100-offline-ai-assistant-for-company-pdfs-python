from reportlab.pdfgen import canvas

PAGES = [
    ("Acme Corp Employee Handbook", "Office hours are 9am to 5pm, Monday to Friday, remote work needs approval."),
    ("Refund Policy", "Customers can request a full refund within 30 days of purchase, no questions asked."),
    ("Shipping Policy", "Orders ship within 2 business days and express shipping costs an extra fee."),
]

def make_pdf():
    c = canvas.Canvas("sample.pdf")
    for title, sentence in PAGES:
        c.setFont("Helvetica", 10)
        y = 760
        c.drawString(72, y, title)
        for n in range(1, 31):
            y -= 14
            c.drawString(72, y, f"{n}. {sentence}")
        c.showPage()
    c.save()

if __name__ == "__main__":
    make_pdf()
