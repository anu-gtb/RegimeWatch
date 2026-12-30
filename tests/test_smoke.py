import config

def test_config_is_sane():
  assert config.NUM_OF_BANKS>0
  assert len(config.ACTIONS)==4
  assert 0 < config.MIN_CAPITAL_RATIO < 1
  assert 0 < config.MIN_LIQUIDITY_RATIO < 1