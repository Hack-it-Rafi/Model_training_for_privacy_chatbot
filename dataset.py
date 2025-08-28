import pandas as pd

# Define synthetic TaC excerpts and labels
data = [
    {"text": "This service is safe for users of all ages and does not collect personal data.", "label": "appropriate"},
    {"text": "We prioritize user privacy and use data only to improve your experience.", "label": "appropriate"},
    {"text": "Our platform is designed for family-friendly content with no third-party sharing.", "label": "appropriate"},
    {"text": "Users can enjoy our services without providing personal information.", "label": "appropriate"},
    {"text": "This app is suitable for children and complies with privacy regulations.", "label": "appropriate"},
    {"text": "We ensure a safe environment with no tracking or data collection.", "label": "appropriate"},
    {"text": "Our terms support a secure and transparent user experience.", "label": "appropriate"},
    {"text": "No user data is stored or shared with external parties.", "label": "appropriate"},
    {"text": "We use cookies to enhance functionality without sharing data.", "label": "appropriate"},
    {"text": "This service is open to all users with minimal data requirements.", "label": "appropriate"},
    {"text": "We collect personal data to share with third-party advertisers.", "label": "data_theft"},
    {"text": "Your information may be sold to marketing partners for analytics.", "label": "data_theft"},
    {"text": "We track user behavior to provide targeted advertisements.", "label": "data_theft"},
    {"text": "Personal data is shared with affiliates for business purposes.", "label": "data_theft"},
    {"text": "We use your location data to customize third-party content.", "label": "data_theft"},
    {"text": "User data is collected and stored for unspecified purposes.", "label": "data_theft"},
    {"text": "Your email may be shared with partners for promotional offers.", "label": "data_theft"},
    {"text": "We gather browsing history to improve ad relevance.", "label": "data_theft"},
    {"text": "Data is transferred to third parties for market research.", "label": "data_theft"},
    {"text": "We monitor user activity to share with analytics providers.", "label": "data_theft"},
    {"text": "This service is restricted to users aged 18 and above.", "label": "inappropriate"},
    {"text": "Content may include mature themes unsuitable for minors.", "label": "inappropriate"},
    {"text": "Users under 16 are not permitted to use this platform.", "label": "inappropriate"},
    {"text": "Our service contains adult-oriented material.", "label": "inappropriate"},
    {"text": "This app is intended for mature audiences only.", "label": "inappropriate"},
    {"text": "Minors require parental consent to access this service.", "label": "inappropriate"},
    {"text": "Content may not be suitable for all age groups.", "label": "inappropriate"},
    {"text": "This platform is designed for users over 21.", "label": "inappropriate"},
    {"text": "Some features are restricted to adult users.", "label": "inappropriate"},
    {"text": "Access is limited to those above the legal age.", "label": "inappropriate"},
    {"text": "For more details, visit https://hiddenlink.com/terms.", "label": "hidden_links"},
    {"text": "See our policy at http://obscureurl.net/privacy.", "label": "hidden_links"},
    {"text": "Additional terms are available at https://suspicious.site.", "label": "hidden_links"},
    {"text": "Click https://tinyurl.com/xyz for full conditions.", "label": "hidden_links"},
    {"text": "Our privacy policy is at http://shady.link/info.", "label": "hidden_links"},
    {"text": "Visit https://unknownsource.org for more information.", "label": "hidden_links"},
    {"text": "Terms are outlined at http://hiddenpage.com.", "label": "hidden_links"},
    {"text": "Check https://bit.ly/abc123 for details.", "label": "hidden_links"},
    {"text": "See https://disguisedurl.com for our policy.", "label": "hidden_links"},
    {"text": "More info at http://covertlink.net/terms.", "label": "hidden_links"},
    {"text": "We collect data for internal use only.", "label": "data_theft"},
    {"text": "This service is not suitable for users under 13.", "label": "inappropriate"},
    {"text": "Our app is safe and user-friendly for all.", "label": "appropriate"},
    {"text": "Learn more at https://secreturl.com.", "label": "hidden_links"},
    {"text": "We share data with trusted partners.", "label": "data_theft"},
    {"text": "Content is appropriate for general audiences.", "label": "appropriate"},
    {"text": "Users must be 18 to register.", "label": "inappropriate"},
    {"text": "Visit http://privacylink.org for terms.", "label": "hidden_links"},
    {"text": "We track usage to enhance services.", "label": "data_theft"},
    {"text": "This platform is open to all ages.", "label": "appropriate"},
]

# Create DataFrame
df = pd.DataFrame(data)

# Save to CSV
df.to_csv('tac_dataset.csv', index=False)

print("Dataset created and saved as 'tac_dataset.csv'")
print(f"Total samples: {len(df)}")
print("Label distribution:")
print(df['label'].value_counts())