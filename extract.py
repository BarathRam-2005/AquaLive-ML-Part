import PyPDF2
import re
import csv

def extract_data_from_pdf(pdf_path, output_csv):
    # Regular expression pattern to match the desired fields
    # This pattern captures: latitude, longitude, date, and DTWL
    pattern = r'(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(\d{2}-\d{2}-\d{2,4})\s+(\d+\.?\d*)'
    
    data = []
    
    with open(pdf_path, 'rb') as pdf_file:
        pdf_reader = PyPDF2.PdfReader(pdf_file)
        
        for page_num in range(len(pdf_reader.pages)):
            page = pdf_reader.pages[page_num]
            text = page.extract_text()
            
            # Find all matches of the pattern in the page text
            matches = re.findall(pattern, text)
            
            for match in matches:
                latitude, longitude, date, dtwl = match
                data.append([latitude, longitude, date, dtwl])
    
    # Write to CSV file
    with open(output_csv, 'w', newline='', encoding='utf-8') as csv_file:
        writer = csv.writer(csv_file)
        # Write header
        writer.writerow(['LATITUDE', 'LONGITUDE', 'Date', 'DTWL'])
        # Write data
        writer.writerows(data)
    
    print(f"Extracted {len(data)} records to {output_csv}")

# Usage
pdf_path = 'Data3.pdf'  # Replace with your PDF file path
output_csv = 'Data3.csv'
extract_data_from_pdf(pdf_path, output_csv)