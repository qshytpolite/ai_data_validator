# src/core/reporter.py
import json
import pandas as pd
from typing import Dict, List, Any
from tabulate import tabulate

class ValidationReporter:
    """Generates comprehensive validation reports"""
    
    def __init__(self):
        self.reports = []
    
    def add_report(self, report: Dict[str, Any]):
        """Add a validation report"""
        self.reports.append(report)
    
    def generate_summary_report(self) -> str:
        """Generate a summary report"""
        if not self.reports:
            return "No validation reports available."
        
        summary_data = []
        for report in self.reports:
            validator_type = report.get('validator_type', 'Unknown')
            check_name = report.get('check_name', 'Unknown')
            status = report.get('result', {}).get('status', 'UNKNOWN')
            
            summary_data.append({
                'Validator Type': validator_type,
                'Check Name': check_name,
                'Status': status
            })
        
        df = pd.DataFrame(summary_data)
        summary_table = tabulate(df, headers='keys', tablefmt='grid', showindex=False)
        
        # Calculate overall statistics
        total_checks = len(summary_data)
        passed_checks = len([x for x in summary_data if x['Status'] == 'PASS'])
        failed_checks = len([x for x in summary_data if x['Status'] == 'FAIL'])
        warning_checks = len([x for x in summary_data if x['Status'] == 'WARNING'])
        
        summary_stats = f"""
Validation Summary Report
=========================
Total Checks: {total_checks}
Passed: {passed_checks}
Failed: {failed_checks}
Warnings: {warning_checks}
Success Rate: {passed_checks/total_checks*100:.1f}%
        """
        
        return summary_stats + "\n\nDetailed Results:\n" + summary_table
    
    def generate_detailed_report(self) -> str:
        """Generate a detailed report with all findings"""
        if not self.reports:
            return "No validation reports available."
        
        detailed_report = "Detailed Validation Report\n"
        detailed_report += "=" * 40 + "\n\n"
        
        for i, report in enumerate(self.reports, 1):
            detailed_report += f"Check {i}: {report['check_name']}\n"
            detailed_report += f"Type: {report['validator_type']}\n"
            detailed_report += f"Status: {report['result'].get('status', 'UNKNOWN')}\n"
            
            # Format result details
            result = report['result']
            for key, value in result.items():
                if key != 'status':
                    detailed_report += f"  {key}: {value}\n"
            
            detailed_report += "\n" + "-" * 40 + "\n\n"
        
        return detailed_report
    
    def export_to_json(self, filepath: str):
        """Export reports to JSON file"""
        with open(filepath, 'w') as f:
            json.dump(self.reports, f, indent=2, default=str)
    
    def export_to_html(self, filepath: str):
        """Export reports to HTML file"""
        df = pd.DataFrame([{
            'Validator Type': r.get('validator_type', 'Unknown'),
            'Check Name': r.get('check_name', 'Unknown'),
            'Status': r.get('result', {}).get('status', 'UNKNOWN')
        } for r in self.reports])
        
        html_content = f"""
        <html>
        <head>
            <title>Data Validation Report</title>
            <style>
                table {{ border-collapse: collapse; width: 100%; }}
                th, td {{ border: 1px solid black; padding: 8px; text-align: left; }}
                th {{ background-color: #f2f2f2; }}
                .PASS {{ background-color: #90EE90; }}
                .FAIL {{ background-color: #FFB6C1; }}
                .WARNING {{ background-color: #FFD700; }}
            </style>
        </head>
        <body>
            <h1>Data Validation Report</h1>
            {df.to_html(classes='validation-table', index=False, escape=False)}
        </body>
        </html>
        """
        
        with open(filepath, 'w') as f:
            f.write(html_content)