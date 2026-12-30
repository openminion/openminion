// SPDX-License-Identifier: Apache-2.0
pragma solidity 0.8.30;

contract TokenApproval {
    mapping(address => mapping(address => uint256)) public allowance;

    function approve(address spender, uint256 amount) external returns (bool) {
        allowance[msg.sender][spender] = amount;
        return true;
    }
}

contract AllowanceTest {
    function testZeroValueChangesAllowance() public {
        TokenApproval token = new TokenApproval();
        address spender = address(7);
        uint256 beforeBalance = address(this).balance;
        assert(token.allowance(address(this), spender) == 0);
        assert(token.approve(spender, 7));
        assert(token.allowance(address(this), spender) == 7);
        assert(address(this).balance == beforeBalance && address(token).balance == 0);
    }
}
