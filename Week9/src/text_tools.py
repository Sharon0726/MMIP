"""Five distinct deterministic functions for a fictional stationery shop."""
from common import Registry
R=Registry()
CATALOG={"notebook":{"price":120,"stock":20},"pen":{"price":30,"stock":50},"ssd":{"price":900,"stock":5},"keyboard":{"price":600,"stock":2}}
@R.tool
def lookup_product(sku:str):
 """Return unit price in TWD. sku is exactly notebook, pen, ssd or keyboard; never invent product codes."""
 return {"sku":sku,"unit_price":CATALOG[sku]["price"],"currency":"TWD"}
@R.tool
def check_inventory(sku:str,quantity:int):
 """Check requested quantity against stock; return available quantity."""
 if quantity<0:raise ValueError("quantity must be nonnegative")
 stock=CATALOG[sku]["stock"]
 return {"sku":sku,"requested":quantity,"stock":stock,"available_quantity":min(quantity,stock),"fulfilled":quantity<=stock}
@R.tool
def calculate_subtotal(items:list):
 """Sum a basket of objects {sku, quantity}; does NOT check inventory."""
 if not items:raise ValueError("empty basket")
 total=0
 for item in items:
  if set(item)!={"sku","quantity"} or not isinstance(item["quantity"],int) or item["quantity"]<0:raise ValueError("invalid basket item")
  total+=CATALOG[item["sku"]]["price"]*item["quantity"]
 return {"subtotal":total,"currency":"TWD","items":items}
@R.tool
def apply_discount(subtotal:float,code:str):
 """STUDENT10 reduces merchandise subtotal by 10%; NONE gives no discount."""
 if subtotal<0:raise ValueError("negative subtotal")
 if code not in ["STUDENT10","NONE"]:raise ValueError("unknown discount")
 amount=round(subtotal*(0.9 if code=="STUDENT10" else 1.0),2)
 return {"discounted_subtotal":amount,"discount":round(subtotal-amount,2),"code":code}
@R.tool
def quote_shipping(discounted_subtotal:float,city:str):
 """Shipping is free at discounted subtotal >=1000; otherwise Hsinchu=80, Taipei=60. Returns total payable."""
 if discounted_subtotal<0:raise ValueError("negative subtotal")
 cost={"Hsinchu":80,"Taipei":60}[city] if discounted_subtotal<1000 else 0
 return {"shipping":cost,"total":round(discounted_subtotal+cost,2),"currency":"TWD"}

# Explicit semantic constraints are part of the interface presented to both models.
for name in ["lookup_product","check_inventory"]:
 R.schemas[name]["parameters"]["properties"]["sku"]["enum"]=list(CATALOG)
R.schemas["check_inventory"]["parameters"]["properties"]["quantity"]["minimum"]=0
R.schemas["calculate_subtotal"]["parameters"]["properties"]["items"].update({
 "minItems":1,"items":{"type":"object","properties":{"sku":{"type":"string","enum":list(CATALOG)},"quantity":{"type":"integer","minimum":0}},"required":["sku","quantity"],"additionalProperties":False}})
R.schemas["apply_discount"]["parameters"]["properties"]["code"]["enum"]=["STUDENT10","NONE"]
R.schemas["apply_discount"]["parameters"]["properties"]["subtotal"]["minimum"]=0
R.schemas["quote_shipping"]["parameters"]["properties"]["city"]["enum"]=["Hsinchu","Taipei"]
R.schemas["quote_shipping"]["parameters"]["properties"]["discounted_subtotal"]["minimum"]=0
