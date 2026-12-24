"""Rule-based skill extraction using a curated lexicon (no machine learning)."""
from src.preprocessing.tokenizer import tokenize

_LEXICON = """
Python|Java|JavaScript|TypeScript|C++|C#|PHP|Ruby|Swift|Kotlin|Scala|Rust|Perl|MATLAB|SAS|Bash|PowerShell|HTML|CSS|R Programming|Golang|Visual Basic|VBA|COBOL
React|Angular|Vue.js|Node.js|Django|Flask|Spring Boot|Spring|.NET|ASP.NET|Ruby on Rails|Laravel|jQuery|Bootstrap|REST API|GraphQL|Redux|Next.js
SQL|NoSQL|MySQL|PostgreSQL|Oracle|SQL Server|MongoDB|Redis|Elasticsearch|Cassandra|Snowflake|Redshift|BigQuery|Hadoop|Spark|Kafka|Airflow|ETL|Data Warehousing|Data Modeling
Data Analysis|Data Visualization|Data Mining|Data Science|Data Engineering|Data Governance|Statistics|Machine Learning|Deep Learning|NLP|Natural Language Processing|Computer Vision
TensorFlow|PyTorch|Scikit-learn|Pandas|NumPy|Tableau|Power BI|Looker|Excel|Microsoft Excel|A/B Testing|Predictive Modeling|Business Intelligence|Big Data
AWS|Azure|Google Cloud|GCP|Docker|Kubernetes|Terraform|Ansible|Jenkins|CI/CD|Git|GitHub|Linux|Unix|Windows Server|DevOps|Networking|TCP/IP|Cloud Computing|Microservices
Cybersecurity|Information Security|Penetration Testing|SIEM|Firewall|VPN|VMware|Active Directory|SharePoint|ServiceNow|ITIL|Help Desk|Technical Support|System Administration
Agile|Scrum|Kanban|Jira|Confluence|Salesforce|SAP|Workday|NetSuite|QuickBooks|ERP|CRM
Selenium|Test Automation|QA|Quality Assurance|Unit Testing|CAD|AutoCAD|SolidWorks|Six Sigma|Lean Manufacturing|PLC|Quality Control|Root Cause Analysis|Preventive Maintenance
Welding|CNC|Blueprint Reading|OSHA|Forklift|Electrical Troubleshooting|HVAC|Machine Operation
Accounting|Accounts Payable|Accounts Receivable|Bookkeeping|GAAP|Financial Reporting|Financial Analysis|Financial Modeling|Budgeting|Forecasting|Auditing|Payroll|Tax Preparation
Reconciliation|Underwriting|Risk Management|Compliance|Banking|Credit Analysis|General Ledger|Cost Accounting|CPA
SEO|SEM|Social Media|Content Marketing|Email Marketing|Google Analytics|Google Ads|Copywriting|Digital Marketing|Brand Management|Market Research|Marketing Strategy|Public Relations
Event Planning|Lead Generation|Cold Calling|Business Development|Account Management|B2B|B2C|Sales|Negotiation
Photoshop|Illustrator|InDesign|Figma|Sketch|UX Design|UI Design|Graphic Design|Video Editing|Adobe Creative Suite|Technical Writing|Editing|Proofreading
Recruiting|Talent Acquisition|Onboarding|Employee Relations|Benefits Administration|HRIS|Performance Management|Training and Development|Scheduling|Data Entry
Microsoft Office|Microsoft Word|PowerPoint|Outlook|Google Workspace|Customer Service|Call Center|Inventory Management|Supply Chain|Logistics|Procurement|Shipping and Receiving
Project Management|Program Management|Product Management|Stakeholder Management|Process Improvement|Change Management|Vendor Management|Contract Management|Operations Management|Strategic Planning
Patient Care|Nursing|CPR|BLS|ACLS|Phlebotomy|Medical Coding|Medical Billing|ICD-10|HIPAA|EMR|Electronic Medical Records|Epic|Triage|Medication Administration|Case Management
Clinical Research|Pharmacy|Wound Care|Vital Signs|IV Therapy|Telemetry|Critical Care|Pediatrics|Home Health|Physical Therapy|Mental Health|Behavioral Health|Infection Control|Dental|Radiology
Lesson Planning|Classroom Management|Curriculum Development|Tutoring|Food Safety|Food Preparation|Cash Handling|Point of Sale|POS|Merchandising|CDL|Truck Driving
Customer Experience|Public Speaking|Presentation Skills|Mentoring|Coaching
"""

_PHRASES = {}
for _name in _LEXICON.replace("\n", "|").split("|"):
    _name = _name.strip()
    if _name:
        _key = tuple(tokenize(_name))
        if _key:
            _PHRASES.setdefault(_key, _name)

_FIRST = frozenset(key[0] for key in _PHRASES)
_MAX_LEN = max(len(key) for key in _PHRASES)

def extract_skills(text):
    """Return the unique lexicon skills (canonical names) found in ``text``, in order of appearance."""
    tokens = tokenize(text)
    found = {}
    i, n = 0, len(tokens)
    while i < n:
        if tokens[i] in _FIRST:
            for size in range(min(_MAX_LEN, n - i), 0, -1):
                name = _PHRASES.get(tuple(tokens[i:i + size]))
                if name:
                    found.setdefault(name, None)
                    i += size
                    break
            else:
                i += 1
        else:
            i += 1
    return list(found)

def skill_phrase_token(name):
    """Phrase token for a multi-word skill (``project_management``); None for single words."""
    tokens = tokenize(name)
    return "_".join(tokens) if len(tokens) > 1 else None

