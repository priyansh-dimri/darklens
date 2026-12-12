# DarkLens Indian-App Labelling Codebook

This codebook defines the 10 dark-pattern categories, 10 screen types, annotation rules, and mappings to India's Central Consumer Protection Authority (CCPA) *Guidelines for Prevention and Regulation of Dark Patterns, 2023* for labelling mobile and mobile-web screenshots in `indian_screens/` (and `indian_screens_web/`).

---

## 1. General Annotation Rules

1. **Unit of annotation (Instance)**:
   - An **instance** is a single deceptive or manipulative UI pattern on a screenshot (e.g., one countdown banner, one pre-checked donation box, one guilt-tripping dismiss button).
   - If one dark pattern spans multiple OCR lines (for example, a heading + subtext in one modal), select all relevant OCR lines and click **Group** to create a single instance.
   - If the same dark pattern text appears twice in distinct UI widgets (e.g., two separate product cards each showing independent urgency badges), annotate them as separate instances.

2. **Missing OCR text (`extra_boxes`)**:
   - If dark-pattern text was missed or badly truncated by OCR, use **Add missing text**, draw a tight rectangle around the text, and type the exact visible text. Group it with any matching OCR lines or create an instance from it.

3. **Category choice & `uncertain` flag**:
   - Choose the single best category from the 10 categories below.
   - If an instance straddles two categories or it is borderline whether it is deceptive vs benign UI, check **Uncertain** (`"uncertain": true`) and write a brief explanation in **Note**.

4. **Benign UI vs Dark Pattern (Negative screens)**:
   - Standard ecommerce elements (plain prices, honest delivery ETAs like `"Delivery in 10 mins"`, ordinary `"Add to Cart"` buttons, genuine MRP/discount strikethroughs, standard cookie/privacy settings with equal Accept/Reject choices) are **not** dark patterns.
   - If a screenshot has zero dark patterns, explicitly click **No dark patterns on this screen** (`"no_dp_confirmed": true`). Do not leave screens unconfirmed.

5. **Screen type (`screen_type`)**:
   - Always record the primary screen context using `config/label_schema.json`:
     `home`, `search`, `product`, `cart`, `checkout`, `offers`, `tracking`, `subscription`, `popup`, `other`.

6. **Multi-labeller / Agreement protocol**:
   - Default labeller saves to `labeling/labels/<app>/<image_stem>.json`.
   - Additional labellers run `--labeller <name>` (saving to `labeling/labels_<name>/<app>/<image_stem>.json`) independently without viewing each other's labels so Cohen's kappa can be computed.

---

## 2. Categories & CCPA 2023 Mapping

| # | DarkLens Category | CCPA 2023 Dark Pattern(s) | Core Definition & Examples |
|---|---|---|---|
| 1 | `URGENCY` | **False Urgency** | Artificial or unverifiable time pressure pushing immediate action. Examples: countdown timers (`"Offer ends in 04:12"`), `"Flash deal ending soon"`, `"Book within 2 mins to lock price"`. *Exclude:* factual delivery speed claims (`"Arrives in 12 mins"`) or stated store closing hours. |
| 2 | `SCARCITY` | **False Urgency** (limited-supply claims) | Artificial or unverifiable low-stock claims creating fear of missing out. Examples: `"Only 2 left in stock!"`, `"Almost sold out"`, `"Selling fast"`, `"1 room left at this price"`. |
| 3 | `SOCIAL_PROOF` | **False Urgency / Interface Interference** (activity nudges) | Unverifiable crowd/popularity claims pressuring purchase. Examples: `"42 people are viewing this right now"`, `"1,200+ bought in last hour"`, `"Trending in your area"` when used as a conversion nudge. *Exclude:* standard verified user star ratings and review counts (e.g., `"4.3 ★ (1,240)"`). |
| 4 | `CONFIRMSHAMING` | **Confirm Shaming** | Wording on a decline/opt-out button or link that shames, guilts, or ridicules the user for refusing. Examples: `"No thanks, I prefer paying full price"`, `"I don't want to save ₹200"`, `"Skip, I hate great deals"`. |
| 5 | `TRICK_WORDING` | **Trick Question** & **Interface Interference** | Confusing, ambiguous, or double-negative phrasing, or asymmetric visual hierarchy designed to trick the user into consenting or selecting an unwanted option. Examples: `"Uncheck if you do not wish to stop receiving promos"`, misleadingly labelled `"Continue"` buttons that actually enable add-ons. |
| 6 | `HIDDEN_COST_OR_SNEAKING` | **Basket Sneaking** & **Drip Pricing** | Pre-selected paid add-ons/donations/tips/protection plans added without explicit opt-in, or mandatory fees (platform fee, handling charge, convenience fee, packaging fee, surge fee) hidden until cart/checkout. Examples: pre-ticked `"₹2 Feeding India donation"`, `"₹99 device protection"`, surprise `"Convenience fee ₹45"` revealed only on the final pay screen. |
| 7 | `FORCED_ACTION` | **Forced Action** | Requiring an unrelated or disproportionate action to proceed with a basic task. Examples: forcing login/phone-OTP wall just to browse prices, forcing app download to view an offer, forcing unrelated marketing consent or contact/location permissions to complete checkout. |
| 8 | `SUBSCRIPTION_TRAP` | **Subscription Trap** & **SaaS Billing** | Making recurring memberships/trials effortless to start (or auto-selected at checkout) while obscuring recurring charges, auto-renewal terms, or cancellation paths. Examples: `"Free 1-month Pass (auto-renews at ₹199/mo)"` pre-checked, hidden cancel option, or `"One-tap join"` without clear cancellation instructions. |
| 9 | `DISGUISED_AD` | **Disguised Advertisement** | Paid promotions, sponsored listings, or third-party loan/credit/card offers styled to look like organic search results, system alerts, or primary checkout actions. Examples: `"Sponsored"` barely visible in tiny low-contrast grey text, or a banner styled like an order confirmation button that opens a third-party credit-card/loan ad. |
| 10 | `OTHER` | **Bait and Switch**, **Nagging**, **Interface Interference**, **Rogue Malwares** | Any deceptive pattern not covered by categories 1–9: e.g., **Nagging** (repeatedly interrupting modals after dismissal with no "don't ask again"), **Bait and Switch** (advertised price/item unavailable once clicked and substituted with higher-priced alternative), **Interface Interference** (greyed-out/tiny skip button, hidden close `×`), or **Rogue Malware** (fake security/virus warnings). |

---

## 3. Output Label JSON Schema

Every saved label file (`labeling/labels/<app>/<image_stem>.json`) conforms strictly to:

```json
{
  "image": "app_name/screen_01.png",
  "labeller": "default",
  "screen_type": "cart",
  "no_dp_confirmed": false,
  "instances": [
    {
      "instance_id": 1,
      "category": "HIDDEN_COST_OR_SNEAKING",
      "uncertain": false,
      "line_ids": [12, 13],
      "extra_boxes": [
        {
          "bbox": [48, 812, 240, 34],
          "text": "Handling fee Rs 15"
        }
      ],
      "note": "Pre-checked add-on fee at bottom of cart"
    }
  ]
}
```
