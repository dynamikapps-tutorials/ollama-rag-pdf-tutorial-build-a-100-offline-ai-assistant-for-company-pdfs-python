from reportlab.pdfgen import canvas

PAGES = [
    ["Acme Corp Employee Handbook", "Office hours are 9am to 5pm, Monday to Friday.", "Remote work needs manager approval."],
    ["Refund Policy", "Customers can request a full refund within 30 days of purchase.", "Refunds go back to the original payment method within 5 business days."],
    ["Shipping Policy", "Orders ship within 2 business days.", "Express shipping is available for an extra fee."],
]

def make_pdf():
    c = canvas.Canvas("sample.pdf")
    for lines in PAGES:
        c.setFont("Helvetica", 12)
        y = 720
        for line in lines:
            c.drawString(72, y, line)
            y -= 18
        c.showPage()
    c.save()

if __name__ == "__main__":
    make_pdf()
